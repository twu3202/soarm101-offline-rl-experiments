"""RLPD-style replay buffer: 50% prior demo + 50% online sim experience.

Prior demos are pre-loaded from the user's LeRobot dataset (e.g. Twu31/so101_hand_blue_napkin).
Online buffer fills from sim rollouts during training.

Each minibatch is built by sampling B/2 from each source — keeps critic grounded in real demos
while still able to learn from exploration.
"""
from __future__ import annotations

import numpy as np
import torch


class RLPDBuffer:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        capacity: int = 200_000,
        prior_capacity: int = 50_000,
        device: str = "cuda",
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device

        # --- Online buffer (FIFO, fills during training) ---
        self.online = self._alloc(capacity)
        self.online_size = 0
        self.online_idx = 0
        self.online_capacity = capacity

        # --- Prior demo buffer (loaded once, then read-only) ---
        self.prior = self._alloc(prior_capacity)
        self.prior_size = 0
        self.prior_capacity = prior_capacity

    def _alloc(self, n):
        return {
            "state":         np.zeros((n, self.state_dim), dtype=np.float32),
            "action":        np.zeros((n, self.action_dim), dtype=np.float32),
            "reward":        np.zeros((n, 1), dtype=np.float32),
            "next_state":    np.zeros((n, self.state_dim), dtype=np.float32),
            "done":          np.zeros((n, 1), dtype=np.float32),
            "base_action":   np.zeros((n, self.action_dim), dtype=np.float32),
        }

    def add_online(self, state, action, reward, next_state, done, base_action):
        i = self.online_idx % self.online_capacity
        self.online["state"][i] = state
        self.online["action"][i] = action
        self.online["reward"][i] = reward
        self.online["next_state"][i] = next_state
        self.online["done"][i] = float(done)
        self.online["base_action"][i] = base_action
        self.online_idx += 1
        self.online_size = min(self.online_capacity, self.online_idx)

    def load_prior_demos(self, demos: list[dict]):
        """`demos` is a list of frame dicts with keys state/action/reward/next_state/done/base_action.

        For LeRobot datasets where reward isn't logged, set reward = 0 for non-terminal frames
        and reward = 1 for final frame of each episode (sparse handoff success signal).
        """
        n = min(len(demos), self.prior_capacity)
        for i, d in enumerate(demos[:n]):
            self.prior["state"][i] = d["state"]
            self.prior["action"][i] = d["action"]
            self.prior["reward"][i] = d.get("reward", 0.0)
            self.prior["next_state"][i] = d["next_state"]
            self.prior["done"][i] = float(d.get("done", False))
            # If demos came from teleop, base_action = action (no separate base policy)
            self.prior["base_action"][i] = d.get("base_action", d["action"])
        self.prior_size = n
        print(f"[RLPD] Loaded {n} prior demo transitions")

    def sample(self, batch_size: int) -> dict:
        """50/50 split from prior + online. Returns torch tensors on self.device."""
        half = batch_size // 2
        # Prior half
        if self.prior_size > 0:
            prior_idx = np.random.randint(0, self.prior_size, size=half)
            prior_batch = {k: v[prior_idx] for k, v in self.prior.items()}
        else:
            prior_batch = None

        # Online half (when online is small, sample with replacement)
        if self.online_size > 0:
            online_idx = np.random.randint(0, self.online_size, size=half)
            online_batch = {k: v[online_idx] for k, v in self.online.items()}
        else:
            online_batch = None

        # Combine
        if prior_batch is None and online_batch is None:
            raise RuntimeError("Buffer empty")
        if prior_batch is None:
            batch = online_batch
        elif online_batch is None:
            batch = prior_batch
        else:
            batch = {k: np.concatenate([prior_batch[k], online_batch[k]]) for k in prior_batch}

        return {k: torch.as_tensor(v, device=self.device) for k, v in batch.items()}

    def __len__(self):
        return self.online_size + self.prior_size


def load_lerobot_demos_for_rlpd(repo_id: str, max_episodes: int | None = None) -> list[dict]:
    """Load LeRobot dataset and convert to RLPD-format transitions.

    Each (s_t, a_t, r_t, s_{t+1}, done_t) transition.
    Reward = 1.0 on final frame of episode (sparse handoff success), 0 elsewhere.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(repo_id)
    transitions = []
    if max_episodes is None:
        ep_range = range(ds.num_episodes)
    else:
        ep_range = range(min(max_episodes, ds.num_episodes))

    for ep_idx in ep_range:
        ep_data = LeRobotDataset(repo_id, episodes=[ep_idx])
        n = len(ep_data)
        for t in range(n - 1):
            s = ep_data[t]
            sn = ep_data[t + 1]
            transitions.append({
                "state": s["observation.state"].numpy(),
                "action": s["action"].numpy(),
                "reward": 0.0,
                "next_state": sn["observation.state"].numpy(),
                "done": False,
                "base_action": s["action"].numpy(),  # treat IL demo as its own base
            })
        # Terminal transition with reward 1
        if n >= 1:
            s = ep_data[n - 1]
            transitions.append({
                "state": s["observation.state"].numpy(),
                "action": s["action"].numpy(),
                "reward": 1.0,
                "next_state": s["observation.state"].numpy(),  # terminal: s' = s
                "done": True,
                "base_action": s["action"].numpy(),
            })
    print(f"[RLPD] Converted {len(transitions)} transitions from {repo_id}")
    return transitions
