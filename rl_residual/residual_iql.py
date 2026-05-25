"""Residual IQL — SmolVLA provides base action; residual policy adds small correction.

  total_action = clip(base_action_norm + RESIDUAL_FRACTION × residual, -1, 1)

Where:
  - base_action_norm: SmolVLA's prediction, normalized to [-1, 1]
  - residual: actor output, tanh-squashed in [-1, 1]
  - RESIDUAL_FRACTION: hyperparam, fraction of action range residual can shift (default 0.2)
  - clip enforces normalized action stays in valid range

Critic Q(state, total_action) — evaluates the FULL action, not just residual.
Same IQL machinery (expectile V, twin Q, AWR actor loss).

Residual target during training:
  r_target = (demo_action_norm - base_action_norm) / RESIDUAL_FRACTION
  r_target = clip(r_target, -0.999, 0.999)

When demo_action == base_action (SmolVLA already gets it right):
  r_target = 0 → actor learns to output ~0 → total = base = SmolVLA

When demo_action differs (SmolVLA wrong):
  r_target = the small correction needed → actor learns to predict it
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

# Reuse Normalizer, GaussianActor, TwinQ, ValueNet, expectile_loss from rl_iql
sys.path.insert(0, str(Path(__file__).parent.parent / "rl_iql"))
from iql import (
    GaussianActor, TwinQ, ValueNet, Normalizer, expectile_loss,
    EXPECTILE, TEMPERATURE, DISCOUNT, TARGET_TAU,
    ACTOR_LR, CRITIC_LR, VALUE_LR,
    HIDDEN_DIM, N_HIDDEN_LAYERS, ADV_CLIP_MAX,
)


class ResidualNormalizer(Normalizer):
    """Same as Normalizer but with `to_residual` and `from_residual` helpers."""

    def to_residual_target(self, demo_action_raw: torch.Tensor,
                            base_action_raw: torch.Tensor,
                            residual_fraction: float) -> torch.Tensor:
        """Compute target residual in [-1, 1] space.

        demo_action_norm - base_action_norm = (RESIDUAL_FRACTION) × residual
        residual = (demo_norm - base_norm) / RESIDUAL_FRACTION
        """
        demo_norm = self.norm_action(demo_action_raw)
        base_norm = self.norm_action(base_action_raw)
        residual = (demo_norm - base_norm) / max(residual_fraction, 1e-6)
        return residual.clamp(-0.999, 0.999)

    def combine(self, base_action_raw: torch.Tensor,
                 residual: torch.Tensor,
                 residual_fraction: float) -> torch.Tensor:
        """Combine raw base action with [-1,1] residual → return RAW total action."""
        base_norm = self.norm_action(base_action_raw)
        total_norm = (base_norm + residual_fraction * residual).clamp(-1.0, 1.0)
        return self.denorm_action(total_norm)

    def combine_norm(self, base_action_raw: torch.Tensor,
                     residual: torch.Tensor,
                     residual_fraction: float) -> torch.Tensor:
        """Combine and return NORMALIZED total action (for critic input)."""
        base_norm = self.norm_action(base_action_raw)
        return (base_norm + residual_fraction * residual).clamp(-1.0, 1.0)


class ResidualIQLAgent:
    """IQL where actor outputs residual on top of frozen base action."""

    def __init__(self, state_dim: int, action_dim: int,
                 normalizer: ResidualNormalizer,
                 residual_fraction: float = 0.2,
                 device: str = "cuda",
                 expectile: float = EXPECTILE,
                 temperature: float = TEMPERATURE,
                 discount: float = DISCOUNT,
                 target_tau: float = TARGET_TAU,
                 actor_lr: float = ACTOR_LR,
                 critic_lr: float = CRITIC_LR,
                 value_lr: float = VALUE_LR,
                 hidden_dim: int = HIDDEN_DIM,
                 n_hidden: int = N_HIDDEN_LAYERS,
                 dropout: float = 0.0,
                 weight_decay: float = 0.0):
        self.device = device
        self.expectile = expectile
        self.temperature = temperature
        self.discount = discount
        self.target_tau = target_tau
        self.normalizer = normalizer
        self.residual_fraction = residual_fraction
        self.action_dim = action_dim

        # Actor input: state + base_action_norm (so it knows what it's modifying)
        actor_in = state_dim + action_dim
        self.actor = GaussianActor(actor_in, action_dim, hidden_dim=hidden_dim,
                                    n_hidden=n_hidden, dropout=dropout).to(device)
        # Critic input: state + total_action (not residual)
        self.critic = TwinQ(state_dim, action_dim, hidden_dim=hidden_dim,
                             n_hidden=n_hidden, dropout=dropout).to(device)
        self.critic_target = TwinQ(state_dim, action_dim, hidden_dim=hidden_dim,
                                    n_hidden=n_hidden, dropout=dropout).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.critic_target.parameters():
            p.requires_grad = False
        # Value input: state only (same as IQL)
        self.value = ValueNet(state_dim, hidden_dim=hidden_dim, n_hidden=n_hidden,
                               dropout=dropout).to(device)

        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=actor_lr,
                                            weight_decay=weight_decay)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=critic_lr,
                                             weight_decay=weight_decay)
        self.value_opt = torch.optim.AdamW(self.value.parameters(), lr=value_lr,
                                            weight_decay=weight_decay)

    def update(self, batch: dict) -> dict:
        """One gradient step. Batch keys: state, action, base_action, base_action_next,
        reward, next_state, done — all RAW (un-normalized)."""
        s = self.normalizer.norm_state(batch["state"])
        s_next = self.normalizer.norm_state(batch["next_state"])
        base_raw = batch["base_action"]
        base_next_raw = batch["base_action_next"]
        demo_raw = batch["action"]
        r = batch["reward"].squeeze(-1) if batch["reward"].dim() > 1 else batch["reward"]
        done = batch["done"].squeeze(-1).float() if batch["done"].dim() > 1 else batch["done"].float()

        # === Normalize base actions, build actor input ===
        base_norm = self.normalizer.norm_action(base_raw)
        base_next_norm = self.normalizer.norm_action(base_next_raw)
        actor_input_s = torch.cat([s, base_norm], dim=-1)        # current step
        actor_input_s_next = torch.cat([s_next, base_next_norm], dim=-1)  # next step

        # === Demo total action (in normalized space, for critic) ===
        demo_norm = self.normalizer.norm_action(demo_raw)
        # The demo_residual that the actor *should* have output
        demo_residual = self.normalizer.to_residual_target(
            demo_raw, base_raw, self.residual_fraction
        )

        # === Value loss: V(s) ← upper expectile of Q(s, demo_total_action) ===
        with torch.no_grad():
            q1_t, q2_t = self.critic_target(s, demo_norm)
            q_min = torch.min(q1_t, q2_t)
        v = self.value(s)
        value_loss = expectile_loss(q_min - v, self.expectile)
        self.value_opt.zero_grad(); value_loss.backward(); self.value_opt.step()

        # === Critic loss: Q(s, demo_total_action) ← r + γ V(s') ===
        with torch.no_grad():
            v_next = self.value(s_next)
            target_q = r + (1.0 - done) * self.discount * v_next
        q1, q2 = self.critic(s, demo_norm)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad(); critic_loss.backward(); self.critic_opt.step()

        # === Actor loss: AWR — match demo_residual, weighted by advantage ===
        with torch.no_grad():
            q1_a, q2_a = self.critic_target(s, demo_norm)
            adv = torch.min(q1_a, q2_a) - self.value(s)
            weights = torch.exp(self.temperature * adv).clamp(max=ADV_CLIP_MAX)
        log_prob = self.actor.log_prob(actor_input_s, demo_residual)
        actor_loss = -(weights * log_prob).mean()
        self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()

        # === Target Polyak ===
        with torch.no_grad():
            for p, p_t in zip(self.critic.parameters(), self.critic_target.parameters()):
                p_t.data.mul_(1.0 - self.target_tau).add_(p.data, alpha=self.target_tau)

        # === Useful diagnostic: residual size ===
        with torch.no_grad():
            mean_pred, _ = self.actor(actor_input_s)
            residual_pred = torch.tanh(mean_pred)
            residual_mag = residual_pred.abs().mean().item()
            target_mag = demo_residual.abs().mean().item()

        return {
            "value_loss": value_loss.item(),
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "q_mean": q_min.mean().item(),
            "v_mean": v.mean().item(),
            "adv_mean": adv.mean().item(),
            "weights_mean": weights.mean().item(),
            "weights_max": weights.max().item(),
            "log_prob_mean": log_prob.mean().item(),
            "residual_pred_mag": residual_mag,  # how big are residuals actor predicts
            "residual_target_mag": target_mag,  # how big are demo residuals
        }

    @torch.no_grad()
    def act(self, state_raw_np: np.ndarray, base_action_raw_np: np.ndarray,
            deterministic: bool = True) -> np.ndarray:
        """Return TOTAL action in RAW joint space."""
        s = torch.as_tensor(state_raw_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        b = torch.as_tensor(base_action_raw_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        s_norm = self.normalizer.norm_state(s)
        b_norm = self.normalizer.norm_action(b)
        actor_in = torch.cat([s_norm, b_norm], dim=-1)
        residual = self.actor.sample(actor_in, deterministic=deterministic)
        total_raw = self.normalizer.combine(b, residual, self.residual_fraction)
        return total_raw.squeeze(0).cpu().numpy()

    def state_dict(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "value": self.value.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "value_opt": self.value_opt.state_dict(),
            "residual_fraction": self.residual_fraction,
        }

    def load_state_dict(self, sd: dict):
        self.actor.load_state_dict(sd["actor"])
        self.critic.load_state_dict(sd["critic"])
        self.critic_target.load_state_dict(sd["critic_target"])
        self.value.load_state_dict(sd["value"])
