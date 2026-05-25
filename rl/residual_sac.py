"""Residual SAC actor + critic + RND, on top of frozen SmolVLA base.

Architecture:
    a_final = clip(SmolVLA(obs) + tanh(residual_actor(obs)) * RESIDUAL_SCALE, -1, 1)

The residual policy is a small MLP that takes (state, optional vision features) and
outputs Δa in [-1, +1] which is scaled by RESIDUAL_SCALE before adding to base action.

SAC critic Q(s, a) learns the value of (s, a_final) — standard SAC update.
RND module provides intrinsic reward bonus for novel states.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# Residual policy bound — keeps residual a "correction" not a "rewrite" of the base policy.
# Standard residual RL convention: 0.1-0.3
RESIDUAL_SCALE = 0.2


# ---------------- Residual Actor ----------------

class ResidualActor(nn.Module):
    """Small MLP: state → (mu, log_sigma) for Δa.

    Uses tanh squashing + reparameterization trick (standard SAC actor).
    """
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 256):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden, action_dim)
        self.log_sigma_head = nn.Linear(hidden, action_dim)
        self.log_sigma_min = -5.0
        self.log_sigma_max = 2.0

    def forward(self, state):
        h = self.trunk(state)
        mu = self.mu_head(h)
        log_sigma = torch.clamp(self.log_sigma_head(h), self.log_sigma_min, self.log_sigma_max)
        return mu, log_sigma

    def sample(self, state):
        """Returns (action, log_prob) where action is in [-1, 1] via tanh."""
        mu, log_sigma = self(state)
        sigma = log_sigma.exp()
        normal = torch.distributions.Normal(mu, sigma)
        u = normal.rsample()                    # reparameterized
        a = torch.tanh(u)                       # squash to [-1, 1]
        # Correct log_prob for tanh transform
        log_prob = normal.log_prob(u) - torch.log(1 - a.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return a, log_prob


# ---------------- Twin Critic ----------------

class TwinCritic(nn.Module):
    """Two Q networks for SAC clipped-double-Q."""
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 256):
        super().__init__()
        in_dim = state_dim + action_dim
        self.q1 = self._make_net(in_dim, hidden)
        self.q2 = self._make_net(in_dim, hidden)

    def _make_net(self, in_dim, hidden):
        return nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, state, action):
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa), self.q2(sa)


# ---------------- RND (intrinsic reward) ----------------

class RND(nn.Module):
    """Random Network Distillation for novelty bonus.

    target: fixed random net (no grad)
    predictor: trained to imitate target's output
    novelty(s) = ||predictor(s) - target(s)||^2  →  high for novel s
    """
    def __init__(self, state_dim: int, feature_dim: int = 128):
        super().__init__()
        self.target = self._make_net(state_dim, feature_dim)
        self.predictor = self._make_net(state_dim, feature_dim)
        for p in self.target.parameters():
            p.requires_grad = False
        # Running mean/std for normalization of bonus (keeps scale consistent across training)
        self.register_buffer("bonus_mean", torch.zeros(1))
        self.register_buffer("bonus_std", torch.ones(1))
        self._update_count = 0

    def _make_net(self, in_dim, out_dim):
        return nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, out_dim),
        )

    def compute_bonus(self, state):
        with torch.no_grad():
            tgt = self.target(state)
            pred = self.predictor(state)
            err = (pred - tgt).pow(2).sum(dim=-1, keepdim=True)
        # Normalize by running std for stable scale
        bonus = err / (self.bonus_std + 1e-6)
        return bonus

    def update(self, state, lr: float = 1e-4):
        """Train predictor toward target. Returns loss."""
        tgt = self.target(state).detach()
        pred = self.predictor(state)
        loss = F.mse_loss(pred, tgt)
        return loss

    def update_running_stats(self, errors: torch.Tensor):
        """Update bonus normalization stats (call with raw errors not normalized bonus)."""
        with torch.no_grad():
            self._update_count += 1
            momentum = max(0.01, 1.0 / self._update_count)
            self.bonus_mean = (1 - momentum) * self.bonus_mean + momentum * errors.mean()
            self.bonus_std = (1 - momentum) * self.bonus_std + momentum * errors.std()


# ---------------- Residual SAC Agent ----------------

class ResidualSACAgent:
    """Container: frozen SmolVLA producer + residual actor + critic + RND.

    For training, call:
        - .act(state, base_action) → final action (used in env loop)
        - .update(batch) → optimize critic/actor/RND on a minibatch
    """
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        device: str = "cuda",
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha_init: float = 0.2,
        lr: float = 3e-4,
        bc_weight: float = 0.1,
        rnd_weight: float = 0.5,
    ):
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.bc_weight = bc_weight
        self.rnd_weight = rnd_weight

        self.actor = ResidualActor(state_dim, action_dim).to(device)
        self.critic = TwinCritic(state_dim, action_dim).to(device)
        self.critic_target = TwinCritic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.critic_target.parameters():
            p.requires_grad = False
        self.rnd = RND(state_dim).to(device)

        # SAC entropy temperature (learnable)
        self.log_alpha = torch.tensor(np.log(alpha_init), requires_grad=True, device=device)
        self.target_entropy = -action_dim  # heuristic

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.rnd_opt = torch.optim.Adam(self.rnd.predictor.parameters(), lr=lr)

    @property
    def alpha(self):
        return self.log_alpha.exp().item()

    def act(self, state: np.ndarray, base_action: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Returns final action = clip(base + residual*scale, -1, 1)."""
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            if deterministic:
                mu, _ = self.actor(state_t)
                residual = torch.tanh(mu)
            else:
                residual, _ = self.actor.sample(state_t)
        residual_np = residual.squeeze(0).cpu().numpy()
        final = np.clip(base_action + RESIDUAL_SCALE * residual_np, -1.0, 1.0)
        return final

    def update(self, batch: dict) -> dict:
        """SAC update with RLPD-style prior+online mixing.

        Critic operates on FULL actions (base + RESIDUAL_SCALE * residual, clipped to [-1,1]).
        Actor outputs residual; for critic query we reconstruct full action with the same recipe.

        batch keys: state, action (full), reward, next_state, done, base_action
        """
        state = batch["state"]
        action = batch["action"]              # full final action that was taken
        reward = batch["reward"]
        next_state = batch["next_state"]
        done = batch["done"]
        base_action = batch["base_action"]    # base policy action (zeros in pure-SAC mode)

        # --- RND intrinsic bonus added to reward ---
        with torch.no_grad():
            intrinsic = self.rnd.compute_bonus(next_state)
        total_reward = reward + self.rnd_weight * intrinsic

        # --- Critic update: target Q from next state ---
        with torch.no_grad():
            next_residual, next_log_prob = self.actor.sample(next_state)
            # Reconstruct full next action with same recipe as runtime act()
            next_full_action = torch.clamp(
                base_action + RESIDUAL_SCALE * next_residual, -1.0, 1.0
            )
            q1_next, q2_next = self.critic_target(next_state, next_full_action)
            q_next = torch.min(q1_next, q2_next) - self.alpha * next_log_prob
            target = total_reward + self.gamma * (1 - done) * q_next

        q1, q2 = self.critic(state, action)  # train on stored full action
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # --- Actor update: query critic with FULL action (base + scaled residual) ---
        new_residual, log_prob = self.actor.sample(state)
        new_full_action = torch.clamp(
            base_action + RESIDUAL_SCALE * new_residual, -1.0, 1.0
        )
        q1_new, q2_new = self.critic(state, new_full_action)
        q_new = torch.min(q1_new, q2_new)
        bc_term = self.bc_weight * new_residual.pow(2).mean()  # penalize large residual
        actor_loss = (self.alpha * log_prob - q_new).mean() + bc_term

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # --- Alpha (entropy temperature) update ---
        alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # --- RND predictor update ---
        rnd_loss = self.rnd.update(state)
        self.rnd_opt.zero_grad()
        rnd_loss.backward()
        self.rnd_opt.step()

        # --- Update RND stats + target networks ---
        with torch.no_grad():
            err = (self.rnd.predictor(state) - self.rnd.target(state)).pow(2).sum(dim=-1)
            self.rnd.update_running_stats(err)
            for p, p_targ in zip(self.critic.parameters(), self.critic_target.parameters()):
                p_targ.data.mul_(1 - self.tau)
                p_targ.data.add_(self.tau * p.data)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "rnd_loss": rnd_loss.item(),
            "alpha": self.alpha,
            "intrinsic_mean": intrinsic.mean().item(),
            "bc_term": bc_term.item(),
        }
