"""Probe: can frozen SmolVLA do anything useful in ManiSkill3 sim?

Loads SmolVLA, runs 10 episodes in sim, records:
- grasp success rate
- handoff success rate (target zone delivery)
- final cube distance to target
- typical action distribution

If SmolVLA gets reasonable grasps despite coord mismatches → residual RL on top makes sense.
If SmolVLA flails randomly → ditch SmolVLA in sim, go pure SAC.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from env import make_env


def to_image_tensor(rgb_arr, device, target_size=224):
    """Convert sim RGB (uint8 HxWx3) → SmolVLA-expected tensor (1, 3, H, W) float [0,1].

    SmolVLA expects ~224 or 256 spatial resolution. Sim provides 128x128.
    """
    import torch.nn.functional as F
    if rgb_arr is None:
        return torch.zeros(1, 3, target_size, target_size, device=device)
    if hasattr(rgb_arr, "cpu"):
        rgb_arr = rgb_arr.cpu().numpy()
    rgb_arr = np.asarray(rgb_arr).astype(np.float32) / 255.0
    t = torch.from_numpy(rgb_arr).permute(2, 0, 1).unsqueeze(0).to(device)
    # Resize to target
    if t.shape[-1] != target_size:
        t = F.interpolate(t, size=(target_size, target_size), mode="bilinear", align_corners=False)
    return t


def get_smolvla_action(policy, obs, device, task: str):
    """Returns sim-space action: sim uses pd_joint_target_delta_pos in [-1, 1]."""
    state = torch.tensor(obs["state"], dtype=torch.float32, device=device).unsqueeze(0)
    img = to_image_tensor(obs.get("image_front"), device)
    policy_obs = {
        "observation.state": state,
        "observation.images.handeye": img,
        "observation.images.front": img,
        "task": [task],
    }
    with torch.no_grad():
        action = policy.select_action(policy_obs).squeeze(0).cpu().numpy()
    # SmolVLA outputs normalized [-100, +100]; sim wants [-1, +1]
    # NOTE: this is the coordinate mismatch we're probing — see how badly it screws things up.
    return np.clip(action / 100.0, -1.0, 1.0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smolvla_path", required=True)
    ap.add_argument("--num_episodes", type=int, default=10)
    ap.add_argument("--max_episode_steps", type=int, default=100)
    ap.add_argument("--task", default="Hand me the blue napkin")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dr", action="store_true", help="Enable domain randomization")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}, DR: {args.dr}")

    # === Load SmolVLA ===
    print(f"Loading SmolVLA from {args.smolvla_path}")
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    policy = SmolVLAPolicy.from_pretrained(args.smolvla_path).to(device).eval()

    # === Build env ===
    env = make_env(seed=args.seed, dr_enable=args.dr, max_steps=args.max_episode_steps)

    # === Roll ===
    grasps = 0
    handoffs = 0
    final_dists = []
    action_stats = []
    for ep in range(args.num_episodes):
        policy.reset()
        obs, info = env.reset(seed=args.seed + ep)
        ep_grasped = False
        ep_handoff = False
        ep_actions = []
        for t in range(args.max_episode_steps):
            a = get_smolvla_action(policy, obs, device, args.task)
            ep_actions.append(a)
            obs, r, term, trunc, info = env.step(a)
            comp = info.get("reward_components", {})
            if comp.get("is_grasped", 0) > 0.5:
                ep_grasped = True
            if comp.get("handoff_done", 0) > 0.5:
                ep_handoff = True
            if term or trunc:
                break
        final_dist = info.get("reward_components", {}).get("dist_cube_target", -1)
        final_dists.append(final_dist)
        grasps += int(ep_grasped)
        handoffs += int(ep_handoff)
        action_stats.append(np.stack(ep_actions))
        print(f"  Ep {ep+1}: grasped={ep_grasped} handoff={ep_handoff} "
              f"final_dist={final_dist:.3f}m steps={t+1}")

    # === Action distribution analysis ===
    all_actions = np.concatenate(action_stats, axis=0)
    print("\n=== Action distribution (each row = one joint) ===")
    print(f"  mean: {np.array2string(all_actions.mean(0), precision=3, suppress_small=True)}")
    print(f"  std : {np.array2string(all_actions.std(0),  precision=3, suppress_small=True)}")
    print(f"  min : {np.array2string(all_actions.min(0),  precision=3, suppress_small=True)}")
    print(f"  max : {np.array2string(all_actions.max(0),  precision=3, suppress_small=True)}")
    # If all min/max are saturated at ±1 → SmolVLA outputs are scaled wrong
    sat_lo = (all_actions == -1.0).mean(0)
    sat_hi = (all_actions == +1.0).mean(0)
    print(f"  fraction saturated at -1: {np.array2string(sat_lo, precision=3)}")
    print(f"  fraction saturated at +1: {np.array2string(sat_hi, precision=3)}")

    print(f"\n=== SUMMARY ({args.num_episodes} episodes) ===")
    print(f"  Grasp success:    {grasps}/{args.num_episodes} = {grasps/args.num_episodes:.0%}")
    print(f"  Handoff success:  {handoffs}/{args.num_episodes} = {handoffs/args.num_episodes:.0%}")
    print(f"  Avg final dist:   {np.mean(final_dists):.3f}m  (handoff target at {0:.0f}cm)")

    if grasps >= args.num_episodes * 0.3:
        print("\n[VERDICT] SmolVLA gets some grasps in sim → residual on SmolVLA may be viable")
    elif grasps > 0:
        print("\n[VERDICT] SmolVLA occasionally grasps → marginal, address coord mismatch first")
    else:
        print("\n[VERDICT] SmolVLA can't grasp in sim → drop SmolVLA, do pure SAC in sim (Path A)")

    env.close()


if __name__ == "__main__":
    main()
