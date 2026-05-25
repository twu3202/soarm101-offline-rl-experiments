"""Build residual training dataset by combining v3 transitions + SmolVLA base actions.

Output schema (transitions_residual.npz):
    state                 (N, 6)         float32 — joint qpos at frame t
    action                (N, 6)         float32 — demo action (target)
    base_action           (N, 6)         float32 — SmolVLA's suggested action at frame t
    base_action_next      (N, 6)         float32 — SmolVLA's suggested action at frame t+1
                                                    (needed for critic target Q(s', a') eval)
    reward                (N,)           float32 — v3 gripper-event reward
    next_state            (N, 6)         float32
    done                  (N,)           bool
    episode_id            (N,)           int32
    frame_idx             (N,)           int32

The residual training target is computed on-the-fly during training:
    residual_target = (demo_action - base_action) / (RESIDUAL_FRACTION × action_range)
    then clipped to [-1, 1] (the policy outputs tanh-squashed residual).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transitions",
                    default=r"D:\soarm101\rl_iql\relabeled_state_v3\transitions.npz")
    ap.add_argument("--base_actions",
                    default=r"D:\soarm101\rl_residual\base_actions.npz")
    ap.add_argument("--out",
                    default=r"D:\soarm101\rl_residual\transitions_residual.npz")
    args = ap.parse_args()

    print(f"Loading {args.transitions}")
    tr = np.load(args.transitions)
    state = tr["state"]; action = tr["action"]; reward = tr["reward"]
    next_state = tr["next_state"]; done = tr["done"]
    episode_id = tr["episode_id"]; frame_idx = tr["frame_idx"]
    N = len(state)
    print(f"  N={N}  state_dim={state.shape[1]}  action_dim={action.shape[1]}")

    print(f"\nLoading {args.base_actions}")
    ba = np.load(args.base_actions)
    base_actions = ba["base_actions"]      # (N_total, 6)
    ep_id_arr = ba["ep_id"]
    offset_arr = ba["offset"]
    length_arr = ba["length"]
    print(f"  base_actions shape: {base_actions.shape}")

    # Lookup: ep_id → (offset, length)
    ep_to_off = {int(e): int(o) for e, o in zip(ep_id_arr, offset_arr)}
    ep_to_len = {int(e): int(l) for e, l in zip(ep_id_arr, length_arr)}

    # === Assign base_action and base_action_next per transition ===
    print(f"\nAligning base actions to {N} transitions...")
    base_action_t = np.zeros((N, 6), dtype=np.float32)
    base_action_next_t = np.zeros((N, 6), dtype=np.float32)
    missing = 0
    for i in range(N):
        ep = int(episode_id[i])
        fi = int(frame_idx[i])
        if ep not in ep_to_off:
            missing += 1
            continue
        off = ep_to_off[ep]
        ep_len = ep_to_len[ep]
        if fi < ep_len:
            base_action_t[i] = base_actions[off + fi]
        nfi = fi + 1
        if nfi < ep_len:
            base_action_next_t[i] = base_actions[off + nfi]
        else:
            base_action_next_t[i] = base_actions[off + fi]  # repeat last

    if missing:
        print(f"  WARN: {missing} transitions had no base_action (missing episode)")

    # === Diagnostic: residual size ===
    resid_raw = action - base_action_t
    print(f"\nResidual (demo_action - base_action) stats:")
    print(f"  per-dim mean: {resid_raw.mean(0).round(2)}")
    print(f"  per-dim std:  {resid_raw.std(0).round(2)}")
    print(f"  L2 norm: mean={np.linalg.norm(resid_raw, axis=1).mean():.2f}  "
          f"max={np.linalg.norm(resid_raw, axis=1).max():.2f}")
    action_range = action.max(0) - action.min(0)
    print(f"  per-dim |residual| / action_range × 100%:")
    pct = (np.abs(resid_raw).mean(0) / action_range * 100).round(1)
    for i, p in enumerate(pct):
        print(f"    joint {i}: {p}%")

    # === Save ===
    np.savez(args.out,
             state=state, action=action,
             base_action=base_action_t,
             base_action_next=base_action_next_t,
             reward=reward, next_state=next_state, done=done,
             episode_id=episode_id, frame_idx=frame_idx)
    size_mb = sum(v.nbytes for v in [state, action, base_action_t, base_action_next_t,
                                       reward, next_state, done]) / 1e6
    print(f"\nSaved {args.out}  size: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
