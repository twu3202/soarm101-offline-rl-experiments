"""ManiSkill3 SO-100 handoff env wrapper — refactored after reading SO100GraspCube source.

Key facts:
- DR is BUILT INTO SO100GraspCube-v1 via `domain_randomization_config` kwarg.
  We pass our config dict to gym.make() — env handles cube color/size/friction,
  lighting, camera pose, etc. internally.
- Cube/TCP positions are at `env.unwrapped.cube.pose.p` and `env.unwrapped.agent.tcp_pos`.
- Episode info from env.evaluate() gives us: is_grasped, cube_lifted, reached_object,
  touching_table, success, distance_to_rest_qpos.

This wrapper just adds:
- Handoff reward (delegated to reward.py)
- Per-step privileged info injection (cube_pos, tcp_pos) for the reward function
- Convenient obs format (state + images for downstream policy)
"""
from __future__ import annotations

import os
# === Windows CUDA workaround: SAPIEN expects 'cuda.dll' (Linux name); Windows has nvcuda.dll ===
# We've copied nvcuda.dll → D:\soarm101\cuda_workaround\cuda.dll. Python 3.8+ requires
# os.add_dll_directory (no longer uses PATH). Register BEFORE importing sapien/mani_skill.
if os.path.exists(r"D:\soarm101\cuda_workaround"):
    os.add_dll_directory(r"D:\soarm101\cuda_workaround")
_cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin"
if os.path.exists(_cuda_bin):
    os.add_dll_directory(_cuda_bin)

import numpy as np
import torch
import gymnasium as gym
import mani_skill.envs  # registers envs


# Handoff target zone (in robot base frame) ===
# 15cm × 15cm × 10cm box at +x=0.25m, z=0.20m height (in front of the robot).
HANDOFF_CENTER = np.array([0.25, 0.0, 0.20])
HANDOFF_HALF_EXTENT = np.array([0.075, 0.075, 0.05])


# Default DR config — sensible starting point, override via make_env
DEFAULT_DR_CONFIG = {
    "initial_qpos_noise_scale": 0.02,
    "randomize_lighting": True,
    "max_camera_offset": (0.025, 0.025, 0.025),
    "camera_target_noise": 1e-3,
    "camera_view_rot_noise": 5e-3,
    "camera_fov_noise": np.deg2rad(2.0),
    "cube_half_size_range": (0.022 / 2, 0.028 / 2),
    "cube_friction_mean": 0.3,
    "cube_friction_std": 0.05,
    "cube_friction_bounds": (0.1, 0.5),
    "randomize_cube_color": True,
}


class HandoffWrapper(gym.Wrapper):
    """Adds handoff reward + privileged info extraction + obs convenience.

    DR is handled by the underlying env (we just pass the config through).
    """

    def __init__(self, env, max_steps: int = 200):
        super().__init__(env)
        self.max_steps = max_steps
        self._step_count = 0
        self._last_action = np.zeros(self.action_space.shape, dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._step_count = 0
        self._last_action = np.zeros(self.action_space.shape, dtype=np.float32)
        # Inject privileged info from env attributes
        info = self._enrich_info(info)
        info["handoff_center"] = HANDOFF_CENTER
        return self._format_obs(obs), info

    def step(self, action):
        obs, _, term, trunc, info = self.env.step(action)
        self._step_count += 1
        if self._step_count >= self.max_steps:
            trunc = True

        # Enrich info with cube/tcp positions from env attributes
        info = self._enrich_info(info)

        # Compute custom handoff reward (replaces ManiSkill's compute_dense_reward)
        from reward import compute_handoff_reward
        reward, components = compute_handoff_reward(
            action=action,
            last_action=self._last_action,
            info=info,
            handoff_center=HANDOFF_CENTER,
            handoff_half_extent=HANDOFF_HALF_EXTENT,
        )
        info["reward_components"] = components
        info["handoff_success"] = bool(components.get("handoff_done", 0) > 0.5)

        self._last_action = np.asarray(action).copy().astype(np.float32)
        return self._format_obs(obs), reward, term, trunc, info

    def _enrich_info(self, info: dict) -> dict:
        """Pull cube/tcp positions from env attributes and inject into info dict.

        These come from sim privileged state (won't exist on real arm — sim training only).
        """
        base = self.env.unwrapped
        try:
            cube_pos = base.cube.pose.p   # (B, 3) tensor or (3,) numpy
            tcp_pos = base.agent.tcp_pos  # (B, 3)
            info = dict(info)  # copy to avoid mutating
            info["cube_pos"] = _to_np(cube_pos).flatten()[:3]
            info["tcp_pos"] = _to_np(tcp_pos).flatten()[:3]
        except AttributeError as e:
            # If something's missing, leave zeros — reward will be degenerate but won't crash
            info = dict(info)
            info["cube_pos"] = np.zeros(3, dtype=np.float32)
            info["tcp_pos"] = np.zeros(3, dtype=np.float32)
        return info

    def _format_obs(self, obs):
        """Extract clean obs: state (qpos) + images for downstream policies."""
        if not isinstance(obs, dict):
            return obs
        agent = obs.get("agent", {})
        qpos = _to_np(agent.get("qpos", np.zeros(6))).flatten()[:6].astype(np.float32)

        sensor_data = obs.get("sensor_data", {})
        base_cam = sensor_data.get("base_camera", {})
        rgb = base_cam.get("rgb", None)
        rgb = _to_np(rgb) if rgb is not None else None
        if rgb is not None and rgb.ndim == 4:
            rgb = rgb[0]

        return {
            "state": qpos,
            "image_front": rgb,
            "image_handeye": rgb,  # TODO: wire wrist cam when added
        }


def _to_np(x):
    if x is None:
        return None
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    return np.asarray(x)


def make_env(seed: int = 0, dr_enable: bool = True, max_steps: int = 200,
             render_mode: str = "rgb_array", dr_config: dict | None = None,
             num_envs: int = 1, sim_backend: str = "gpu", render_backend: str = "cpu",
             obs_mode: str = "state_dict"):
    """Factory: SO-100 handoff env with DR.

    Args:
        sim_backend: 'gpu' = fast physics (CUDA required); 'cpu' = slow fallback
        render_backend: 'cpu' = stable (use this); 'gpu' = crashes on RTX 50xx Blackwell
        obs_mode: 'state' = state-only (fast, for pure SAC); 'rgb+segmentation' = images too
        num_envs: parallel env count. With sim=gpu, can go up to 4096; with sim=cpu, keep 1.
    """
    cfg = dict(DEFAULT_DR_CONFIG)
    if dr_config:
        cfg.update(dr_config)

    env = gym.make(
        "SO100GraspCube-v1",
        obs_mode=obs_mode,
        render_mode=render_mode,
        num_envs=num_envs,
        sim_backend=sim_backend,
        render_backend=render_backend,
        domain_randomization=dr_enable,
        domain_randomization_config=cfg,
        max_episode_steps=max_steps,
    )
    env = HandoffWrapper(env, max_steps=max_steps)
    env.reset(seed=seed)
    return env


if __name__ == "__main__":
    # Smoke test
    print("=== Smoke test ===")
    env = make_env(dr_enable=True)
    obs, info = env.reset(seed=0)
    print(f"state shape: {obs['state'].shape}")
    print(f"action_space: {env.action_space}")
    print(f"initial cube_pos: {info['cube_pos']}, tcp_pos: {info['tcp_pos']}")
    print(f"handoff_center: {info['handoff_center']}")

    print("\nStepping 30 random actions...")
    total = 0.0
    for i in range(30):
        a = env.action_space.sample()
        obs, r, term, trunc, info = env.step(a)
        r_val = float(r) if not hasattr(r, "item") else r.item()
        total += r_val
        if i in (0, 5, 15, 29):
            comp = info["reward_components"]
            print(f"  step {i:2d}: r={r_val:+.3f}  is_grasped={comp.get('is_grasped',0)}  "
                  f"dist_tcp_cube={comp.get('dist_tcp_cube',0):.3f}  "
                  f"handoff_done={comp.get('handoff_done',0):.0f}")
        if term or trunc:
            print(f"Episode ended at step {i+1}, total reward = {total:.3f}")
            break

    print(f"\nSmoke test OK. Total return = {total:.3f}")
    env.close()
