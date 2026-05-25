"""V3 reward: 4-phase gripper-event-aligned reward.

V2 caught the two GRIPPER OPEN events but missed the CLOSE event between them
(the actual moment of grasping). V3 adds close#1 detection (the trough between
the two open peaks) to get 4 phase boundaries:

  Phase 0: t < open1                  — idle/approaching, gripper closed
  Phase 1: open1 ≤ t < close1         — gripper opened, descending to grasp
  Phase 2: close1 ≤ t < open2         — GRASPED, moving toward human hand
  Phase 3: open2 ≤ t < success        — releasing into hand
  Phase 4: t ≥ success                — task complete

progress values: 0.0 / 0.2 / 0.5 / 0.8 / 1.0
r_t = progress(t+1) - progress(t)

Reward spikes per episode (4 total):
  cross open1:   +0.2  (preparing to grasp)
  cross close1:  +0.3  (GRASP DONE — largest discrete bump)
  cross open2:   +0.3  (releasing)
  cross success: +0.2 + TERMINAL_BONUS  (complete)

The close#1 event is found by inverting the gripper signal between open1 and
open2 and running find_peaks — i.e. find the deepest trough in that interval.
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

# Gripper peak (OPEN) detection
GRIPPER_PEAK_PROMINENCE = 8.0
GRIPPER_PEAK_MIN_HEIGHT = 15.0
GRIPPER_PEAK_MIN_DIST_S = 2.0
GRIPPER_SMOOTH_WINDOW = 10

# Close#1 detection (trough between two opens)
# Must drop at least this far from peak1 to count as a real "close" event
GRIPPER_TROUGH_MIN_DROP = 10.0

# Phase progress values
PHASE_VALUES = {
    "idle":     0.0,   # before open1
    "descend":  0.2,   # open1 → close1 (gripper opened, descending to grasp)
    "carry":    0.5,   # close1 → open2 (grasped, moving to hand)
    "release":  0.8,   # open2 → success (releasing into hand)
    "done":     1.0,   # after success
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


def find_gripper_opens(gripper: np.ndarray, fps: int) -> list[int]:
    """Local maxima above threshold = OPEN events."""
    win = GRIPPER_SMOOTH_WINDOW
    smoothed = np.convolve(gripper, np.ones(win)/win, mode="same")
    peaks, _ = find_peaks(smoothed,
                           prominence=GRIPPER_PEAK_PROMINENCE,
                           height=GRIPPER_PEAK_MIN_HEIGHT,
                           distance=int(GRIPPER_PEAK_MIN_DIST_S * fps))
    return peaks.tolist()


def find_close_between(gripper: np.ndarray, open1: int, open2: int,
                       min_drop: float = GRIPPER_TROUGH_MIN_DROP) -> int | None:
    """Find the CLOSE event (gripper trough) between two open peaks.

    Strategy: take smoothed gripper in [open1, open2], find minimum.
    Validate that the drop from open1's value is at least min_drop (i.e. it's a
    real close, not noise).

    Returns frame index, or None if no valid trough found.
    """
    if open2 <= open1 + 1:
        return None
    win = GRIPPER_SMOOTH_WINDOW
    smoothed = np.convolve(gripper, np.ones(win)/win, mode="same")
    segment = smoothed[open1:open2]
    if len(segment) < 3:
        return None
    trough_rel = int(np.argmin(segment))
    trough_abs = open1 + trough_rel
    drop = smoothed[open1] - smoothed[trough_abs]
    if drop < min_drop:
        return None
    return trough_abs


def compute_phase_progress(T: int, open1: int, close1: int, open2: int, success: int) -> np.ndarray:
    """Build piecewise-constant progress array of length T with 5 phases."""
    progress = np.zeros(T, dtype=np.float32)
    progress[:open1] = PHASE_VALUES["idle"]
    progress[open1:close1] = PHASE_VALUES["descend"]
    progress[close1:open2] = PHASE_VALUES["carry"]
    progress[open2:success] = PHASE_VALUES["release"]
    progress[success:] = PHASE_VALUES["done"]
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
    ap.add_argument("--out_dir", default=r"D:\soarm101\rl_iql\relabeled_state_v3")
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
        "success_frame": [], "open1": [], "close1": [], "open2": [],
        "close1_method": [],  # "detected" or "fallback_midpoint"
        "status": [],
    }

    start_time = time.time()
    fallback_open_count = 0
    fallback_close_count = 0
    for i, ep_idx in enumerate(ep_indices):
        parquet_path = dataset_root / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet"
        if not parquet_path.exists():
            continue
        ep_data = load_episode_parquet(parquet_path)
        state = ep_data["state"]
        action = ep_data["action"]
        T = len(state)

        # 1. success frame
        success_frame, status = find_success_frame(state, fps=fps)

        # 2. gripper opens
        gripper = state[:, 5]
        opens = find_gripper_opens(gripper, fps=fps)

        if len(opens) >= 2:
            open1, open2 = opens[0], opens[1]
        elif len(opens) == 1:
            open1 = opens[0]
            open2 = (open1 + success_frame) // 2
            fallback_open_count += 1
        else:
            open1 = success_frame // 3
            open2 = (success_frame * 2) // 3
            fallback_open_count += 1

        # 3. close#1 (trough between open1 and open2)
        close1 = find_close_between(gripper, open1, open2)
        close1_method = "detected"
        if close1 is None:
            close1 = (open1 + open2) // 2
            close1_method = "fallback_midpoint"
            fallback_close_count += 1

        # 4. Enforce ordering: open1 < close1 < open2 < success
        open1 = max(0, min(open1, success_frame - 4))
        close1 = max(open1 + 1, min(close1, success_frame - 3))
        open2 = max(close1 + 1, min(open2, success_frame - 2))

        # 5. Truncate
        truncate_to = min(T, success_frame + TAIL_BUFFER_FRAMES + 1)

        # 6. Phase progress
        progress = compute_phase_progress(truncate_to, open1, close1, open2, success_frame)

        np.savez(
            out_dir / "scores_per_episode" / f"episode_{ep_idx:06d}.npz",
            progress=progress, success_frame=success_frame,
            open1=open1, close1=close1, open2=open2, n_opens=len(opens),
            close1_method=close1_method,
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
        meta["open1"].append(open1)
        meta["close1"].append(close1)
        meta["open2"].append(open2)
        meta["close1_method"].append(close1_method)
        meta["status"].append(status)

    print(f"\n  Fallback opens (only 0/1 peak): {fallback_open_count}/{len(ep_indices)}")
    print(f"  Fallback close1 (midpoint used): {fallback_close_count}/{len(ep_indices)}")

    out_transitions = {k: np.concatenate(v, axis=0) for k, v in all_transitions.items()}
    out_meta = {k: np.array(v) for k, v in meta.items()}
    np.savez(out_dir / "transitions.npz", **out_transitions)
    np.savez(out_dir / "episodes_meta.npz", **out_meta)

    N = len(out_transitions["state"])
    print(f"\n========== Summary ==========")
    print(f"Total transitions: {N}")
    r = out_transitions['reward']
    print(f"Reward: mean={r.mean():.4f} std={r.std():.4f} min={r.min():.3f} max={r.max():.3f}")
    nonzero = (np.abs(r) > 1e-4).sum()
    print(f"  non-zero rewards: {nonzero}/{N} ({nonzero/N*100:.2f}%)")
    print(f"Episodes processed: {len(meta['episode_id'])}")
    o1 = np.array(meta['open1']) / fps
    c1 = np.array(meta['close1']) / fps
    o2 = np.array(meta['open2']) / fps
    suc = np.array(meta['success_frame']) / fps
    print(f"Open1  (prep grasp):  mean={o1.mean():.2f}s median={np.median(o1):.2f}s")
    print(f"Close1 (GRASP):       mean={c1.mean():.2f}s median={np.median(c1):.2f}s")
    print(f"Open2  (release):     mean={o2.mean():.2f}s median={np.median(o2):.2f}s")
    print(f"Success (done):       mean={suc.mean():.2f}s median={np.median(suc):.2f}s")
    print(f"\nTotal time: {time.time()-start_time:.1f}s")
    print(f"Outputs in: {out_dir}")


if __name__ == "__main__":
    main()
