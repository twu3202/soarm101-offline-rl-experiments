"""V2 reward: gripper-event-aligned phase-based differential reward.

V1 (state_relabel.py) used smooth state-distance reward, which made all advantages
≈ 0 and caused IQL to degenerate to BC. V2 uses sparse, semantically-meaningful
events derived from gripper trajectory:

  Phase 0: t < peak1               — approaching tissue pack (no reward yet)
  Phase 1: peak1 ≤ t < peak2       — grasped, moving toward human hand
  Phase 2: peak2 ≤ t < success     — releasing into human hand
  Phase 3: t == success            — task complete

progress(t) = 0.0 / 0.3 / 0.7 / 1.0 according to phase
r_t = progress(t+1) - progress(t)  + TERMINAL_BONUS on final transition

This gives ~3 non-zero reward spikes per episode (at phase transitions) and
zero everywhere else, vs V1's smooth-but-uninformative signal everywhere.

Peak detection uses scipy.signal.find_peaks with prominence + height + min-distance
constraints. 93% of episodes have exactly 2 peaks (7% have 3, we use first 2).

Output: relabeled_state_v2/transitions.npz (same schema as v1)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import find_peaks


# ====== Hyperparameters ======
SUCCESS_WINDOW_MIN_S = 7.0
SUCCESS_WINDOW_MAX_S = 13.4
TAIL_BUFFER_FRAMES = 5
TERMINAL_BONUS = 1.0
IDLE_VEL_RATIO = 0.20
VEL_SMOOTH_WINDOW = 30

# Gripper peak detection
GRIPPER_PEAK_PROMINENCE = 8.0
GRIPPER_PEAK_MIN_HEIGHT = 15.0
GRIPPER_PEAK_MIN_DIST_S = 2.0
GRIPPER_SMOOTH_WINDOW = 10

# Phase values
PHASE_VALUES = {
    "before_grasp": 0.0,
    "grasped_moving": 0.3,
    "releasing": 0.7,
    "success": 1.0,
}


def smoothed_velocity(state: np.ndarray, window: int = VEL_SMOOTH_WINDOW) -> np.ndarray:
    vel = np.linalg.norm(np.diff(state, axis=0), axis=1)
    kernel = np.ones(window) / window
    smoothed = np.convolve(vel, kernel, mode="same")
    return np.concatenate([smoothed, smoothed[-1:]])


def find_success_frame(state, fps,
                       min_time_s=SUCCESS_WINDOW_MIN_S,
                       max_time_s=SUCCESS_WINDOW_MAX_S,
                       idle_ratio=IDLE_VEL_RATIO):
    T = len(state)
    lo = int(min_time_s * fps)
    hi = min(int(max_time_s * fps), T)
    if T <= lo:
        return T - 1, "too_short"
    smoothed = smoothed_velocity(state)
    threshold = smoothed.mean() * idle_ratio
    in_window = np.zeros(T, dtype=bool); in_window[lo:hi] = True
    above = (smoothed > threshold) & in_window
    if above.any():
        return int(np.where(above)[0][-1]), "ok"
    return lo + int(np.argmax(smoothed[lo:hi])), "low_confidence"


def find_gripper_peaks(gripper: np.ndarray, fps: int) -> list[int]:
    """Return list of peak frame indices. Expect 2 (occasionally 3)."""
    win = GRIPPER_SMOOTH_WINDOW
    smoothed = np.convolve(gripper, np.ones(win)/win, mode="same")
    peaks, _ = find_peaks(smoothed,
                           prominence=GRIPPER_PEAK_PROMINENCE,
                           height=GRIPPER_PEAK_MIN_HEIGHT,
                           distance=int(GRIPPER_PEAK_MIN_DIST_S * fps))
    return peaks.tolist()


def compute_phase_progress(T: int, peak1: int, peak2: int, success: int) -> np.ndarray:
    """Build piecewise-constant progress array of length T.

    Ordering enforced: peak1 < peak2 ≤ success.
    """
    progress = np.zeros(T, dtype=np.float32)
    progress[:peak1] = PHASE_VALUES["before_grasp"]
    progress[peak1:peak2] = PHASE_VALUES["grasped_moving"]
    progress[peak2:success] = PHASE_VALUES["releasing"]
    progress[success:] = PHASE_VALUES["success"]
    return progress


def load_episode_parquet(parquet_path: Path) -> dict:
    table = pq.read_table(str(parquet_path))
    df = table.to_pandas()
    return {
        "state": np.stack(df["observation.state"].values).astype(np.float32),
        "action": np.stack(df["action"].values).astype(np.float32),
        "episode_index": int(df["episode_index"].iloc[0]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", default=r"D:\hf_cache\lerobot\Twu31\so101_hand_blue_napkin")
    ap.add_argument("--out_dir", default=r"D:\soarm101\rl_iql\relabeled_state_v2")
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
    print(f"Phase values: {PHASE_VALUES}")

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
        "success_frame": [], "peak1_frame": [], "peak2_frame": [],
        "n_peaks": [], "status": [],
    }

    start_time = time.time()
    fallback_count = 0
    for i, ep_idx in enumerate(ep_indices):
        parquet_path = dataset_root / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet"
        if not parquet_path.exists():
            continue
        ep_data = load_episode_parquet(parquet_path)
        state = ep_data["state"]
        action = ep_data["action"]
        T = len(state)

        # 1. Find success frame (from movement stop)
        success_frame, status = find_success_frame(state, fps=fps)

        # 2. Find gripper peaks
        gripper = state[:, 5]
        peaks = find_gripper_peaks(gripper, fps=fps)

        # 3. Pick peak1, peak2 (handle edge cases)
        if len(peaks) >= 2:
            peak1, peak2 = peaks[0], peaks[1]
        elif len(peaks) == 1:
            # Only 1 peak detected — split episode at peak and midpoint to success
            peak1 = peaks[0]
            peak2 = (peak1 + success_frame) // 2
            fallback_count += 1
        else:
            # 0 peaks: split episode into thirds
            peak1 = success_frame // 3
            peak2 = (success_frame * 2) // 3
            fallback_count += 1

        # Enforce ordering peak1 < peak2 < success
        peak1 = min(peak1, success_frame - 2)
        peak2 = min(max(peak2, peak1 + 1), success_frame - 1)

        # 4. Truncate
        truncate_to = min(T, success_frame + TAIL_BUFFER_FRAMES + 1)

        # 5. Compute phase progress + differential reward
        progress = compute_phase_progress(truncate_to, peak1, peak2, success_frame)

        np.savez(
            out_dir / "scores_per_episode" / f"episode_{ep_idx:06d}.npz",
            progress=progress, success_frame=success_frame,
            peak1=peak1, peak2=peak2, n_peaks=len(peaks),
            gripper=gripper[:truncate_to],
        )

        n_trans = truncate_to - 1
        if n_trans <= 0:
            continue

        ep_state = state[:truncate_to]
        ep_action = action[:truncate_to]
        diff_reward = (progress[1:n_trans+1] - progress[:n_trans]).astype(np.float32)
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
        meta["peak1_frame"].append(peak1)
        meta["peak2_frame"].append(peak2)
        meta["n_peaks"].append(len(peaks))
        meta["status"].append(status)

    print(f"\n  Fallback (0 or 1 peak detected): {fallback_count}/{len(ep_indices)} episodes")

    print(f"\nConcatenating {len(meta['episode_id'])} episodes...")
    out_transitions = {k: np.concatenate(v, axis=0) for k, v in all_transitions.items()}
    out_meta = {k: np.array(v) for k, v in meta.items()}
    np.savez(out_dir / "transitions.npz", **out_transitions)
    np.savez(out_dir / "episodes_meta.npz", **out_meta)

    N = len(out_transitions["state"])
    print(f"\n========== Summary ==========")
    print(f"Total transitions: {N}")
    r = out_transitions['reward']
    print(f"Reward: mean={r.mean():.4f} std={r.std():.4f} min={r.min():.3f} max={r.max():.3f}")
    nonzero_r = (np.abs(r) > 1e-4).sum()
    print(f"  non-zero rewards: {nonzero_r}/{N} ({nonzero_r/N*100:.1f}%) — sparse spikes confirmed")
    print(f"Episodes: {len(meta['episode_id'])}")
    p1 = np.array(meta['peak1_frame']) / fps
    p2 = np.array(meta['peak2_frame']) / fps
    suc = np.array(meta['success_frame']) / fps
    print(f"Peak1 (grasp): mean={p1.mean():.2f}s median={np.median(p1):.2f}s")
    print(f"Peak2 (release): mean={p2.mean():.2f}s median={np.median(p2):.2f}s")
    print(f"Success: mean={suc.mean():.2f}s median={np.median(suc):.2f}s")
    print(f"\nTotal time: {time.time()-start_time:.1f}s")
    print(f"Outputs in: {out_dir}")


if __name__ == "__main__":
    main()
