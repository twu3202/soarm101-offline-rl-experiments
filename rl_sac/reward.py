"""Reward function for SO-100 handoff task.

Reads cube_pos / tcp_pos / is_grasped / cube_lifted etc. from info dict
(populated by HandoffWrapper._enrich_info from env.unwrapped privileged state).

Reward components:
    R_approach      : dense, gripper → cube
    R_grasp         : sparse +1 when (is_grasped AND cube_lifted)
    R_delivery      : dense after grasp, cube → handoff_center
    R_handoff       : sparse +5 when cube delivered in target zone (final success)
    R_smoothness    : -|Δaction|² (anti-jerk)
    R_step          : -0.01 per step (encourage speed)
    R_touching_table: -2 if gripper touches table (safety)

NOTE: R_bc (residual magnitude) and R_RND (intrinsic) are added by the RL trainer,
not here. This function only handles env-side reward.
"""
from __future__ import annotations
import numpy as np


# === Coefficients (tune!) ===
TASK_SUCCESS_BONUS    = 5.0   # one-shot when handoff complete (in target zone + grasped + lifted)
GRASP_BONUS           = 1.0   # one-shot when cube is grasped + lifted
APPROACH_REWARD_SCALE = 1.0   # dense: tcp closer to cube
DELIVERY_REWARD_SCALE = 1.0   # dense (after grasp): cube closer to handoff_center
STEP_PENALTY          = -0.01 # encourage efficiency
SMOOTHNESS_SCALE      = -0.02 # penalize per-step action change
TOUCHING_TABLE_PENALTY = -2.0 # safety: don't ram into table
LIFT_BONUS_HEIGHT_M   = 0.05  # bonus for lifting cube this high above table


def compute_handoff_reward(
    action: np.ndarray,
    last_action: np.ndarray,
    info: dict,
    handoff_center: np.ndarray,
    handoff_half_extent: np.ndarray,
) -> tuple[float, dict]:
    """Returns (scalar_reward, per_component_dict).

    info MUST contain (from HandoffWrapper._enrich_info):
        cube_pos: (3,) numpy
        tcp_pos: (3,) numpy
        is_grasped: bool/tensor
        cube_lifted: bool/tensor
        reached_object: bool/tensor
        touching_table: bool/tensor
    """
    # ===== Pull signals from info =====
    cube_pos = np.asarray(info.get("cube_pos", np.zeros(3))).flatten()[:3]
    tcp_pos = np.asarray(info.get("tcp_pos", np.zeros(3))).flatten()[:3]
    is_grasped = _scalar(info.get("is_grasped", 0))
    cube_lifted = _scalar(info.get("cube_lifted", 0))
    touching_table = _scalar(info.get("touching_table", 0))

    # ===== R_approach (dense) =====
    dist_tcp_cube = float(np.linalg.norm(tcp_pos - cube_pos))
    r_approach = APPROACH_REWARD_SCALE * (1.0 - np.tanh(5.0 * dist_tcp_cube))

    # ===== R_grasp (sparse, one-shot per step) =====
    grasped_and_lifted = is_grasped and cube_lifted
    r_grasp = GRASP_BONUS if grasped_and_lifted else 0.0

    # ===== R_delivery (dense, only after grasp) =====
    dist_cube_target = float(np.linalg.norm(cube_pos - handoff_center))
    r_delivery = 0.0
    if is_grasped:
        r_delivery = DELIVERY_REWARD_SCALE * np.exp(-2.0 * dist_cube_target)

    # ===== R_handoff (sparse final success) =====
    in_target_zone = bool(np.all(np.abs(cube_pos - handoff_center) < handoff_half_extent))
    handoff_done = grasped_and_lifted and in_target_zone
    r_handoff = TASK_SUCCESS_BONUS if handoff_done else 0.0

    # ===== R_smoothness (anti-jerk) =====
    a = np.asarray(action).flatten().astype(np.float32)
    la = np.asarray(last_action).flatten().astype(np.float32)
    action_delta = a - la
    r_smooth = SMOOTHNESS_SCALE * float(np.sum(action_delta ** 2))

    # ===== R_touching_table (safety) =====
    r_table = TOUCHING_TABLE_PENALTY if touching_table else 0.0

    # ===== Step penalty =====
    r_step = STEP_PENALTY

    total = r_approach + r_grasp + r_delivery + r_handoff + r_smooth + r_table + r_step

    components = {
        "approach":     float(r_approach),
        "grasp_bonus":  float(r_grasp),
        "delivery":     float(r_delivery),
        "handoff_done": float(r_handoff),
        "smoothness":   float(r_smooth),
        "touching_table": float(r_table),
        "step_penalty": float(r_step),
        "total":        float(total),
        # diagnostics
        "dist_tcp_cube":     dist_tcp_cube,
        "dist_cube_target":  dist_cube_target,
        "is_grasped":        float(bool(is_grasped)),
        "cube_lifted":       float(bool(cube_lifted)),
        "in_target_zone":    float(in_target_zone),
    }
    return float(total), components


def _scalar(x) -> bool:
    """Convert torch tensor / numpy scalar / Python value → bool."""
    if x is None:
        return False
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    if hasattr(x, "item"):
        try:
            return bool(x.item())
        except (ValueError, RuntimeError):
            return bool(np.asarray(x).flatten()[0])
    if hasattr(x, "__len__"):
        return bool(np.asarray(x).flatten()[0])
    return bool(x)
