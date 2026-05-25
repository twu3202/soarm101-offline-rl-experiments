"""Implicit Q-Learning (IQL) for SO-ARM101 offline RL.

Reference: Kostrikov et al. 2022, "Offline Reinforcement Learning with Implicit Q-Learning"

Three networks:
  - Actor π(a|s)        : Gaussian MLP, tanh-squashed in normalized action space
  - Critic (twin) Q1,Q2 : (s, a) → scalar
  - Value V(s)          : separate net, learned via expectile regression

Losses (per Kostrikov):
  V loss      : L_τ(min(Q̄1, Q̄2)(s,a) - V(s))       where L_τ = expectile_loss
                τ=0.7 (asymmetric — penalizes overestimation 0.3, underestimation 0.7)
  Q loss      : ((r + γ·V(s')·(1-done)) - Q(s,a))²    twin networks summed
  Actor loss  : -E[exp(β·(min(Q1,Q2)(s,a) - V(s))) · log π(a|s)]   AWR-style
                β=3.0, weights clipped to 100 for stability

Key design choices for SO-ARM101:
  - State normalization (per-dim mean/std from buffer)
  - Action normalization (per-dim min/max → [-1, 1]); policy outputs tanh∈[-1,1]
  - Critic target soft-update (Polyak) τ=0.005
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


# ====== Hyperparameters (Kostrikov defaults, gym-locomotion proven) ======
EXPECTILE = 0.7        # IQL τ — asymmetric V loss
TEMPERATURE = 3.0      # IQL β — AWR weight sharpness
DISCOUNT = 0.99
TARGET_TAU = 0.005     # critic target Polyak
ACTOR_LR = 3e-4
CRITIC_LR = 3e-4
VALUE_LR = 3e-4
HIDDEN_DIM = 256
N_HIDDEN_LAYERS = 2
MIN_LOG_STD = -5.0
MAX_LOG_STD = 2.0
ADV_CLIP_MAX = 100.0   # exp(β·A) clipped to prevent NaN


def mlp(input_dim: int, hidden_dim: int, output_dim: int, n_hidden: int,
        dropout: float = 0.0) -> nn.Sequential:
    """MLP with optional dropout after each hidden activation."""
    layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    layers += [nn.Linear(hidden_dim, output_dim)]
    return nn.Sequential(*layers)


class GaussianActor(nn.Module):
    """π(a|s) — tanh-squashed Gaussian. Outputs in normalized action space [-1, 1]."""
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = HIDDEN_DIM,
                 n_hidden: int = N_HIDDEN_LAYERS, dropout: float = 0.0):
        super().__init__()
        self.trunk = mlp(state_dim, hidden_dim, 2 * action_dim, n_hidden, dropout=dropout)
        self.action_dim = action_dim

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.trunk(state)
        mean, log_std = out.split(self.action_dim, dim=-1)
        log_std = log_std.clamp(MIN_LOG_STD, MAX_LOG_STD)
        return mean, log_std

    def sample(self, state: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """Sample action in [-1, 1] (tanh-squashed)."""
        mean, log_std = self(state)
        if deterministic:
            return torch.tanh(mean)
        std = log_std.exp()
        normal = Normal(mean, std)
        z = normal.rsample()
        return torch.tanh(z)

    def log_prob(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """log π(a|s) for a given (pre-tanh) action. Used in AWR loss.

        We assume action is in [-1, 1]; we invert tanh to get pre-squash sample.
        """
        mean, log_std = self(state)
        # Clamp to avoid atanh(±1) = ±inf
        action_clipped = action.clamp(-0.999, 0.999)
        pre_tanh = torch.atanh(action_clipped)
        normal = Normal(mean, log_std.exp())
        log_prob = normal.log_prob(pre_tanh)
        # Tanh correction: log|d tanh(z)/dz| = log(1 - tanh(z)^2)
        log_prob -= torch.log(1.0 - action_clipped.pow(2) + 1e-6)
        return log_prob.sum(-1)


class TwinQ(nn.Module):
    def __init__(self, state_dim: int, action_dim: int,
                 hidden_dim: int = HIDDEN_DIM, n_hidden: int = N_HIDDEN_LAYERS,
                 dropout: float = 0.0):
        super().__init__()
        self.q1 = mlp(state_dim + action_dim, hidden_dim, 1, n_hidden, dropout=dropout)
        self.q2 = mlp(state_dim + action_dim, hidden_dim, 1, n_hidden, dropout=dropout)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa).squeeze(-1), self.q2(sa).squeeze(-1)


class ValueNet(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = HIDDEN_DIM,
                 n_hidden: int = N_HIDDEN_LAYERS, dropout: float = 0.0):
        super().__init__()
        self.v = mlp(state_dim, hidden_dim, 1, n_hidden, dropout=dropout)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.v(state).squeeze(-1)


def expectile_loss(diff: torch.Tensor, expectile: float = EXPECTILE) -> torch.Tensor:
    """L_τ(u) = |τ - 𝟙(u<0)| · u² . Asymmetric MSE.

    expectile=0.5 = standard MSE. τ>0.5 penalizes negative residuals harder
    (i.e., V undershoots Q). This makes V learn an upper expectile of Q's
    distribution over the dataset — the core IQL trick.
    """
    weight = torch.where(diff > 0, expectile, 1.0 - expectile)
    return (weight * diff.pow(2)).mean()


class Normalizer:
    """Per-dim mean/std for states, per-dim min/max for actions."""
    def __init__(self, state_mean, state_std, action_min, action_max, device="cuda"):
        self.state_mean = torch.as_tensor(state_mean, dtype=torch.float32, device=device)
        self.state_std = torch.as_tensor(state_std, dtype=torch.float32, device=device).clamp(min=1e-3)
        self.action_min = torch.as_tensor(action_min, dtype=torch.float32, device=device)
        self.action_max = torch.as_tensor(action_max, dtype=torch.float32, device=device)
        self.action_range = (self.action_max - self.action_min).clamp(min=1e-3)

    def norm_state(self, s: torch.Tensor) -> torch.Tensor:
        return (s - self.state_mean) / self.state_std

    def norm_action(self, a: torch.Tensor) -> torch.Tensor:
        # to [-1, 1]
        return 2.0 * (a - self.action_min) / self.action_range - 1.0

    def denorm_action(self, a_norm: torch.Tensor) -> torch.Tensor:
        return (a_norm + 1.0) / 2.0 * self.action_range + self.action_min


class IQLAgent:
    def __init__(self, state_dim: int, action_dim: int,
                 normalizer: Normalizer,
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

        self.actor = GaussianActor(state_dim, action_dim, hidden_dim=hidden_dim,
                                    n_hidden=n_hidden, dropout=dropout).to(device)
        self.critic = TwinQ(state_dim, action_dim, hidden_dim=hidden_dim,
                             n_hidden=n_hidden, dropout=dropout).to(device)
        self.critic_target = TwinQ(state_dim, action_dim, hidden_dim=hidden_dim,
                                    n_hidden=n_hidden, dropout=dropout).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.critic_target.parameters():
            p.requires_grad = False
        self.value = ValueNet(state_dim, hidden_dim=hidden_dim, n_hidden=n_hidden,
                               dropout=dropout).to(device)

        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=actor_lr,
                                            weight_decay=weight_decay)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=critic_lr,
                                             weight_decay=weight_decay)
        self.value_opt = torch.optim.AdamW(self.value.parameters(), lr=value_lr,
                                            weight_decay=weight_decay)

    def update(self, batch: dict) -> dict:
        """One gradient step on (V, Q, π) using a sampled batch.

        batch keys: state, action, reward, next_state, done — all torch tensors on device.
        Inputs are RAW (un-normalized); we normalize inside.
        """
        s = self.normalizer.norm_state(batch["state"])
        a = self.normalizer.norm_action(batch["action"])
        r = batch["reward"].squeeze(-1) if batch["reward"].dim() > 1 else batch["reward"]
        s_next = self.normalizer.norm_state(batch["next_state"])
        done = batch["done"].squeeze(-1).float() if batch["done"].dim() > 1 else batch["done"].float()

        # ===== Value loss: expectile regression on min(Q̄1, Q̄2) =====
        with torch.no_grad():
            q1_t, q2_t = self.critic_target(s, a)
            q_min = torch.min(q1_t, q2_t)
        v = self.value(s)
        value_loss = expectile_loss(q_min - v, self.expectile)
        self.value_opt.zero_grad(); value_loss.backward(); self.value_opt.step()

        # ===== Critic loss: standard TD with V(s') as target =====
        with torch.no_grad():
            v_next = self.value(s_next)
            target_q = r + (1.0 - done) * self.discount * v_next
        q1, q2 = self.critic(s, a)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad(); critic_loss.backward(); self.critic_opt.step()

        # ===== Actor loss: AWR =====
        with torch.no_grad():
            q1_a, q2_a = self.critic_target(s, a)
            adv = torch.min(q1_a, q2_a) - self.value(s)
            weights = torch.exp(self.temperature * adv).clamp(max=ADV_CLIP_MAX)
        log_prob = self.actor.log_prob(s, a)
        actor_loss = -(weights * log_prob).mean()
        self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()

        # ===== Target network Polyak =====
        with torch.no_grad():
            for p, p_t in zip(self.critic.parameters(), self.critic_target.parameters()):
                p_t.data.mul_(1.0 - self.target_tau).add_(p.data, alpha=self.target_tau)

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
        }

    @torch.no_grad()
    def act(self, state_raw_np: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Return action in RAW (un-normalized) joint space — caller can send to robot."""
        s = torch.as_tensor(state_raw_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        s_norm = self.normalizer.norm_state(s)
        a_norm = self.actor.sample(s_norm, deterministic=deterministic)
        a_raw = self.normalizer.denorm_action(a_norm)
        return a_raw.squeeze(0).cpu().numpy()

    def state_dict(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "value": self.value.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "value_opt": self.value_opt.state_dict(),
        }

    def load_state_dict(self, sd: dict):
        self.actor.load_state_dict(sd["actor"])
        self.critic.load_state_dict(sd["critic"])
        self.critic_target.load_state_dict(sd["critic_target"])
        self.value.load_state_dict(sd["value"])
        if "actor_opt" in sd: self.actor_opt.load_state_dict(sd["actor_opt"])
        if "critic_opt" in sd: self.critic_opt.load_state_dict(sd["critic_opt"])
        if "value_opt" in sd: self.value_opt.load_state_dict(sd["value_opt"])
