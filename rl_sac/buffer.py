"""Simple FIFO replay buffer for pure SAC (no prior-demo mixing).

If you want to add RLPD-style prior demos later, use rl/rlpd_buffer.py as reference.
"""
from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, state_dim: int, action_dim: int, capacity: int = 200_000, device: str = "cuda"):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.capacity = capacity
        self.device = device

        self.state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.action = np.zeros((capacity, action_dim), dtype=np.float32)
        self.reward = np.zeros((capacity, 1), dtype=np.float32)
        self.next_state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)

        self.size = 0
        self.idx = 0

    def add(self, state, action, reward, next_state, done):
        i = self.idx % self.capacity
        self.state[i] = state
        self.action[i] = action
        self.reward[i] = reward
        self.next_state[i] = next_state
        self.done[i] = float(done)
        self.idx += 1
        self.size = min(self.capacity, self.idx)

    def sample(self, batch_size: int) -> dict:
        idx = np.random.randint(0, self.size, size=batch_size)
        return {
            "state":      torch.as_tensor(self.state[idx], device=self.device),
            "action":     torch.as_tensor(self.action[idx], device=self.device),
            "reward":     torch.as_tensor(self.reward[idx], device=self.device),
            "next_state": torch.as_tensor(self.next_state[idx], device=self.device),
            "done":       torch.as_tensor(self.done[idx], device=self.device),
        }

    def __len__(self):
        return self.size
