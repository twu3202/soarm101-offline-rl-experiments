"""Pure SAC agent for ManiSkill3 SO-100 (no SmolVLA, no residual).

Action space: env's [-1, +1]^6 directly. Actor outputs full action via tanh squashing.
Critic: Q(s, a) where a is the full action.
RND: intrinsic exploration bonus, added to reward at update time.

For sim2real later: this policy is trained PURELY in sim; deployment to real arm
requires resolving the sim/real coord-system mismatch (sim uses delta-position
control, real arm uses absolute normalized positions).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ---------------- Actor (outputs full action in [-1, +1]) ----------------

class SACActor(nn.Module):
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
        mu, log_sigma = self(state)
        sigma = log_sigma.exp()
        normal = torch.distributions.Normal(mu, sigma)
        u = normal.rsample()
        a = torch.tanh(u)  # squash to [-1, 1]
        log_prob = normal.log_prob(u) - torch.log(1 - a.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return a, log_prob


# ---------------- Twin Critic ----------------

class TwinCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 256):
        super().__init__()
        self.q1 = self._make(state_dim + action_dim, hidden)
        self.q2 = self._make(state_dim + action_dim, hidden)

    def _make(self, in_dim, hidden):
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
    def __init__(self, state_dim: int, feature_dim: int = 128):
        super().__init__()
        self.target = self._make(state_dim, feature_dim)
        self.predictor = self._make(state_dim, feature_dim)
        for p in self.target.parameters():
            p.requires_grad = False
        self.register_buffer("bonus_mean", torch.zeros(1))
        self.register_buffer("bonus_std", torch.ones(1))
        self._update_count = 0

    def _make(self, in_dim, out_dim):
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
        return err / (self.bonus_std + 1e-6)

    def update(self, state):
        tgt = self.target(state).detach()
        pred = self.predictor(state)
        return F.mse_loss(pred, tgt)

    def update_running_stats(self, errors: torch.Tensor):
        with torch.no_grad():
            self._update_count += 1
            momentum = max(0.01, 1.0 / self._update_count)
            self.bonus_mean = (1 - momentum) * self.bonus_mean + momentum * errors.mean()
            self.bonus_std = (1 - momentum) * self.bonus_std + momentum * errors.std()


# ---------------- Pure SAC Agent ----------------

class SACAgent:
    """Standard SAC with twin critic + entropy temperature + RND.

    Differences from rl/residual_sac.py:
      - No base_action concept (actor outputs full action directly)
      - No bc_weight (no base policy to anchor to)
      - Critic input = (state, full_action) consistently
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
        rnd_weight: float = 0.5,
    ):
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.rnd_weight = rnd_weight

        self.actor = SACActor(state_dim, action_dim).to(device)
        self.critic = TwinCritic(state_dim, action_dim).to(device)
        self.critic_target = TwinCritic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.critic_target.parameters():
            p.requires_grad = False
        self.rnd = RND(state_dim).to(device)

        self.log_alpha = torch.tensor(np.log(alpha_init), requires_grad=True, device=device)
        self.target_entropy = -float(action_dim)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.rnd_opt = torch.optim.Adam(self.rnd.predictor.parameters(), lr=lr)

    @property
    def alpha(self):
        return self.log_alpha.exp().item()

    def act(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            if deterministic:
                mu, _ = self.actor(s)
                a = torch.tanh(mu)
            else:
                a, _ = self.actor.sample(s)
        return a.squeeze(0).cpu().numpy().astype(np.float32)

    def update(self, batch: dict) -> dict:
        state = batch["state"]
        action = batch["action"]
        reward = batch["reward"]
        next_state = batch["next_state"]
        done = batch["done"]

        with torch.no_grad():
            intrinsic = self.rnd.compute_bonus(next_state)
        total_reward = reward + self.rnd_weight * intrinsic

        # --- Critic update ---
        with torch.no_grad():
            next_action, next_log_prob = self.actor.sample(next_state)
            q1_next, q2_next = self.critic_target(next_state, next_action)
            q_next = torch.min(q1_next, q2_next) - self.alpha * next_log_prob
            target = total_reward + self.gamma * (1 - done) * q_next

        q1, q2 = self.critic(state, action)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # --- Actor update ---
        new_action, log_prob = self.actor.sample(state)
        q1_new, q2_new = self.critic(state, new_action)
        q_new = torch.min(q1_new, q2_new)
        actor_loss = (self.alpha * log_prob - q_new).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # --- Alpha update ---
        alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # --- RND predictor update ---
        rnd_loss = self.rnd.update(state)
        self.rnd_opt.zero_grad()
        rnd_loss.backward()
        self.rnd_opt.step()

        # --- Update RND stats + target nets ---
        with torch.no_grad():
            err = (self.rnd.predictor(state) - self.rnd.target(state)).pow(2).sum(dim=-1)
            self.rnd.update_running_stats(err)
            for p, p_t in zip(self.critic.parameters(), self.critic_target.parameters()):
                p_t.data.mul_(1 - self.tau)
                p_t.data.add_(self.tau * p.data)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "rnd_loss": rnd_loss.item(),
            "alpha": self.alpha,
            "intrinsic_mean": intrinsic.mean().item(),
        }
