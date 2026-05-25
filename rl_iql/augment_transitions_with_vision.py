"""Combine transitions.npz + vision_features.npz → transitions_vision.npz.

Input transitions have state=(N, 6) (qpos). This script augments state with the
SmolVLA vision features for the matching (episode_id, frame_idx) → state_aug=(N, 6 + V).

Both state and next_state get augmented. The output is a drop-in replacement
for transitions.npz with everything else identical (action, reward, done, etc.)

Usage:
    cd D:\\soarm101\\rl_iql
    python augment_transitions_with_vision.py \\
        --transitions D:\\soarm101\\rl_iql\\relabeled_state_v1\\transitions.npz \\
        --features D:\\soarm101\\rl_iql\\relabeled_state_v1\\vision_features.npz \\
        --out D:\\soarm101\\rl_iql\\relabeled_state_v1\\transitions_vision.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transitions", default=r"D:\soarm101\rl_iql\relabeled_state_v1\transitions.npz")
    ap.add_argument("--features", default=r"D:\soarm101\rl_iql\relabeled_state_v1\vision_features.npz")
    ap.add_argument("--out", default=r"D:\soarm101\rl_iql\relabeled_state_v1\transitions_vision.npz")
    args = ap.parse_args()

    print(f"Loading {args.transitions}")
    tr = np.load(args.transitions)
    state = tr["state"]
    action = tr["action"]
    reward = tr["reward"]
    next_state = tr["next_state"]
    done = tr["done"]
    episode_id = tr["episode_id"]
    frame_idx = tr["frame_idx"]
    N = len(state)
    print(f"  N={N}  state.shape={state.shape}")

    print(f"\nLoading {args.features}")
    f = np.load(args.features)
    features = f["features"]                             # (N_total_frames, feat_dim)
    ep_id_arr = f["ep_id"]
    offset_arr = f["offset"]
    length_arr = f["length"]
    feat_dim = features.shape[1]
    print(f"  features.shape={features.shape}  feat_dim={feat_dim}")

    # Build lookup: ep_id → offset
    ep_to_offset = {int(e): int(o) for e, o in zip(ep_id_arr, offset_arr)}
    ep_to_length = {int(e): int(l) for e, l in zip(ep_id_arr, length_arr)}

    # === Build augmented state ===
    print(f"\nAugmenting {N} transitions...")
    state_aug = np.zeros((N, state.shape[1] + feat_dim), dtype=np.float32)
    next_state_aug = np.zeros_like(state_aug)
    state_aug[:, :state.shape[1]] = state
    next_state_aug[:, :state.shape[1]] = next_state

    # Lookup vision feature per (ep, frame)
    skipped = 0
    for i in range(N):
        ep = int(episode_id[i])
        fi = int(frame_idx[i])
        if ep not in ep_to_offset:
            skipped += 1
            continue
        base = ep_to_offset[ep]
        ep_len = ep_to_length[ep]
        # state at frame_idx[i]
        if fi < ep_len:
            state_aug[i, state.shape[1]:] = features[base + fi]
        # next_state at frame_idx[i]+1
        nfi = fi + 1
        if nfi < ep_len:
            next_state_aug[i, state.shape[1]:] = features[base + nfi]
        else:
            # last transition: next_state's vision = same as state (no change)
            next_state_aug[i, state.shape[1]:] = features[base + fi]

    if skipped > 0:
        print(f"  WARNING: skipped {skipped} transitions with missing features")

    # === Save ===
    print(f"\nSaving {args.out}")
    np.savez(args.out,
             state=state_aug,
             action=action,
             reward=reward,
             next_state=next_state_aug,
             done=done,
             episode_id=episode_id,
             frame_idx=frame_idx)
    print(f"  state.shape: {state_aug.shape}")
    print(f"  size on disk: {(state_aug.nbytes + next_state_aug.nbytes)/1e6:.1f} MB")
    print(f"  (vs original transitions.npz state size: {state.nbytes/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
