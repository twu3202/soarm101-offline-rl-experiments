"""State-based reward labeling for SO-ARM101 handoff dataset.

Replaces the failed VLM approach (SigLIP + Qwen2.5-VL both could not discriminate
the top-down view + small blue object). Uses joint state trajectory directly —
demos were recorded by teleop, so "robot stops moving" = "task ended" is 100% reliable.

Pipeline per episode:
1. Compute smoothed joint velocity from observation.state
2. Find LAST frame where smoothed velocity above idle_threshold
   → that's the success_frame (must be in [SUCCESS_WINDOW_MIN_S, SUCCESS_WINDOW_MAX_S])
3. Truncate episode at success_frame + TAIL_BUFFER_FRAMES
4. Compute per-step progress = 1 - normalized_dist(state[t], state[success_frame])
   (As robot's joint config approaches the success pose, progress rises smoothly)
5. Differential reward = progress(t+1) - progress(t), + terminal bonus on last transition

Output format identical to (failed) vlm_relabel*.py outputs:
    out_dir/transitions.npz       — concat across episodes, ready for IQL
    out_dir/episodes_meta.npz     — per-episode summary
    out_dir/scores_per_episode/   — per-frame progress trace (debug)

Runtime: seconds (no GPU, no VLM).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


# ====== Hyperparameters ======
SUCCESS_WINDOW_MIN_S = 7.0
SUCCESS_WINDOW_MAX_S = 13.4

TAIL_BUFFER_FRAMES = 5
TERMINAL_BONUS = 1.0
IDLE_VEL_RATIO = 0.20          # idle = smoothed_vel < ratio × episode_mean_vel
VEL_SMOOTH_WINDOW = 30         # frames (1 second @ 30fps)

# Joint weighting: gripper changes are tiny in unit scale but semantically important.
# Boost gripper joint weight when computing "distance to success pose".
JOINT_WEIGHTS = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.5], dtype=np.float32)


def smoothed_velocity(state: np.ndarray, window: int = VEL_SMOOTH_WINDOW) -> np.ndarray:
    """Return (T,) smoothed velocity magnitude. Boundary-padded so length matches state."""
    vel = np.linalg.norm(np.diff(state, axis=0), axis=1)  # (T-1,)
    pad = window // 2
    kernel = np.ones(window) / window
    smoothed = np.convolve(vel, kernel, mode="same")  # (T-1,)
    # Pad to length T (assume last frame == prev velocity)
    smoothed_full = np.concatenate([smoothed, smoothed[-1:]])
    return smoothed_full


def find_success_frame(
    state: np.ndarray,
    fps: int,
    min_time_s: float = SUCCESS_WINDOW_MIN_S,
    max_time_s: float = SUCCESS_WINDOW_MAX_S,
    idle_ratio: float = IDLE_VEL_RATIO,
) -> tuple[int, float, str]:
    """Find last meaningful movement within [min_time_s, max_time_s].

    Returns (success_frame, mean_velocity, status).
    Strategy:
      1. Compute smoothed velocity over whole episode
      2. Find idle threshold = idle_ratio × mean(vel)
      3. Last frame where smoothed_vel > threshold AND in window = success
      4. If no above-threshold frame in window → fallback to argmax(vel) in window
    """
    T = len(state)
    lo = int(min_time_s * fps)
    hi = min(int(max_time_s * fps), T)
    if T <= lo:
        return T - 1, 0.0, "too_short"

    smoothed = smoothed_velocity(state)
    threshold = smoothed.mean() * idle_ratio
    # Find frames in window above threshold
    in_window = np.zeros(T, dtype=bool)
    in_window[lo:hi] = True
    above = (smoothed > threshold) & in_window
    if above.any():
        success_frame = int(np.where(above)[0][-1])
        status = "ok"
    else:
        # Fallback: argmax velocity in window
        success_frame = lo + int(np.argmax(smoothed[lo:hi]))
        status = "low_confidence"

    return success_frame, float(smoothed.mean()), status


def compute_progress(state: np.ndarray, success_frame: int,
                     joint_weights: np.ndarray = JOINT_WEIGHTS) -> np.ndarray:
    """progress(t) = 1 - normalized_weighted_dist(state[t], state[success_frame]).

    Returns (T,) in [0, 1], with progress(success_frame) = 1.0.
    Distance is weighted L2 in joint space. Normalization uses max-dist over the
    episode so progress is dataset-agnostic.
    """
    T = len(state)
    target = state[success_frame]  # (6,)
    diffs = (state - target) * joint_weights  # (T, 6)
    dist = np.linalg.norm(diffs, axis=1)       # (T,)
    max_dist = dist.max() + 1e-6
    progress = 1.0 - dist / max_dist
    return progress.astype(np.float32)


def load_episode_parquet(parquet_path: Path) -> dict:
    table = pq.read_table(str(parquet_path))
    df = table.to_pandas()
    return {
        "state": np.stack(df["observation.state"].values).astype(np.float32),
        "action": np.stack(df["action"].values).astype(np.float32),
        "frame_index": df["frame_index"].values.astype(np.int64),
        "episode_index": int(df["episode_index"].iloc[0]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", default=r"D:\hf_cache\lerobot\Twu31\so101_hand_blue_napkin")
    ap.add_argument("--out_dir", default=r"D:\soarm101\rl_iql\relabeled_state_v1")
    ap.add_argument("--episodes", default=None)
    args = ap.parse_args()

    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scores_per_episode").mkdir(exist_ok=True)

    info = json.loads((dataset_root / "meta" / "info.json").read_text())
    fps = info["fps"]
    total_episodes = info["total_episodes"]
    print(f"Dataset: {total_episodes} episodes @ {fps}fps")
    print(f"Success window: [{SUCCESS_WINDOW_MIN_S}s, {SUCCESS_WINDOW_MAX_S}s] = "
          f"frames [{int(SUCCESS_WINDOW_MIN_S*fps)}, {int(SUCCESS_WINDOW_MAX_S*fps)}]")

    if args.episodes:
        ep_indices = [int(x) for x in args.episodes.split(",")]
    else:
        ep_indices = list(range(total_episodes))

    all_transitions = {
        "state": [], "action": [], "reward": [], "next_state": [],
        "done": [], "episode_id": [], "frame_idx": [],
    }
    meta = {
        "episode_id": [], "raw_length": [], "truncated_length": [],
        "success_frame": [], "mean_vel": [], "status": [],
    }

    start_time = time.time()
    for i, ep_idx in enumerate(ep_indices):
        parquet_path = dataset_root / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet"
        if not parquet_path.exists():
            print(f"  [skip ep {ep_idx}] missing parquet")
            continue
        ep_data = load_episode_parquet(parquet_path)
        state = ep_data["state"]
        action = ep_data["action"]
        T = len(state)

        success_frame, mean_vel, status = find_success_frame(state, fps=fps)
        truncate_to = min(T, success_frame + TAIL_BUFFER_FRAMES + 1)
        progress = compute_progress(state, success_frame)

        np.savez(
            out_dir / "scores_per_episode" / f"episode_{ep_idx:06d}.npz",
            progress=progress, success_frame=success_frame, status=status,
            smoothed_vel=smoothed_velocity(state),
        )

        ep_state = state[:truncate_to]
        ep_action = action[:truncate_to]
        ep_progress = progress[:truncate_to]

        n_trans = truncate_to - 1
        if n_trans <= 0:
            print(f"  [warn ep {ep_idx}] no transitions")
            continue

        diff_reward = (ep_progress[1:n_trans+1] - ep_progress[:n_trans]).astype(np.float32)
        diff_reward[-1] += TERMINAL_BONUS

        all_transitions["state"].append(ep_state[:n_trans])
        all_transitions["action"].append(ep_action[:n_trans])
        all_transitions["reward"].append(diff_reward)
        all_transitions["next_state"].append(ep_state[1:n_trans+1])
        done = np.zeros(n_trans, dtype=np.bool_); done[-1] = True
        all_transitions["done"].append(done)
        all_transitions["episode_id"].append(np.full(n_trans, ep_idx, dtype=np.int32))
        all_transitions["frame_idx"].append(np.arange(n_trans, dtype=np.int32))

        meta["episode_id"].append(ep_idx)
        meta["raw_length"].append(T)
        meta["truncated_length"].append(truncate_to)
        meta["success_frame"].append(success_frame)
        meta["mean_vel"].append(mean_vel)
        meta["status"].append(status)

        if (i+1) % 20 == 0 or i == len(ep_indices) - 1:
            print(f"  [{i+1}/{len(ep_indices)}] ep {ep_idx}: T={T} success@{success_frame}"
                  f"({success_frame/fps:.1f}s) status={status} trunc={truncate_to} r_sum={diff_reward.sum():.2f}")

    print(f"\nConcatenating {len(meta['episode_id'])} episodes...")
    out_transitions = {k: np.concatenate(v, axis=0) for k, v in all_transitions.items()}
    out_meta = {k: np.array(v) for k, v in meta.items()}
    np.savez(out_dir / "transitions.npz", **out_transitions)
    np.savez(out_dir / "episodes_meta.npz", **out_meta)

    N = len(out_transitions["state"])
    print(f"\n========== Summary ==========")
    print(f"Total transitions: {N}")
    print(f"Reward mean/std: {out_transitions['reward'].mean():.4f} / {out_transitions['reward'].std():.4f}")
    print(f"Reward min/max: {out_transitions['reward'].min():.3f} / {out_transitions['reward'].max():.3f}")
    print(f"Episodes: {len(meta['episode_id'])}")
    print(f"  ok: {sum(1 for s in meta['status'] if s=='ok')}")
    print(f"  low_confidence: {sum(1 for s in meta['status'] if s=='low_confidence')}")
    print(f"  too_short: {sum(1 for s in meta['status'] if s=='too_short')}")
    succ_sec = np.array(meta['success_frame']) / fps
    print(f"Success frame (sec): min={succ_sec.min():.1f}  median={np.median(succ_sec):.1f}  max={succ_sec.max():.1f}")
    print(f"Truncated length: mean={np.mean(meta['truncated_length']):.0f}  "
          f"min={min(meta['truncated_length'])}  max={max(meta['truncated_length'])}")
    print(f"\nTotal time: {time.time()-start_time:.1f}s")
    print(f"Outputs in: {out_dir}")


if __name__ == "__main__":
    main()
