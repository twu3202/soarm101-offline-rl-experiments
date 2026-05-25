"""Replay trained SAC checkpoint, save episode video as MP4.

Loads ANY checkpoint from runs/, plays it in env with rendering, writes video.
Use to compare policy at different training stages (ep 50 vs 200 vs 500).

Usage:
    python visualize.py --ckpt D:\\soarm101\\rl_sac\\runs\\v0_gpu\\sac_ep00050.pt --n_episodes 3
    python visualize.py --ckpt D:\\soarm101\\rl_sac\\runs\\v0_gpu\\sac_ep00200.pt --n_episodes 3 --out compare_ep200.mp4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from env import make_env
from sac import SACAgent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to .pt checkpoint")
    ap.add_argument("--n_episodes", type=int, default=3)
    ap.add_argument("--max_episode_steps", type=int, default=200)
    ap.add_argument("--out", default=None, help="Output MP4 path (default: ckpt name + .mp4)")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deterministic", action="store_true",
                    help="Use mean action (no stochastic sampling)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Default output path
    out_path = Path(args.out) if args.out else Path(args.ckpt).with_suffix(".mp4")
    print(f"Output: {out_path}")

    # === Build env (use CPU sim+render to avoid GPU contention with concurrent training) ===
    env = make_env(seed=args.seed, dr_enable=True, max_steps=args.max_episode_steps,
                    render_mode="rgb_array", sim_backend="cpu", render_backend="cpu")
    state_dim = 6
    action_dim = env.action_space.shape[0]

    # === Load agent + restore weights ===
    agent = SACAgent(state_dim=state_dim, action_dim=action_dim, device=device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    agent.actor.load_state_dict(ckpt["actor"])
    agent.critic.load_state_dict(ckpt["critic"])
    print(f"Loaded ckpt: episode={ckpt.get('episode')}, total_steps={ckpt.get('total_steps')}")

    # Quick stats summary
    if "successes" in ckpt:
        successes = ckpt["successes"]
        returns = ckpt.get("returns", [])
        last20 = successes[-20:] if successes else []
        print(f"  Training: {len(successes)} eps, recent20 success_rate={np.mean(last20) if last20 else 0:.0%}, "
              f"recent20 mean return={np.mean(returns[-20:]) if returns else 0:.2f}")

    # === Rollout + collect frames ===
    import imageio
    writer = imageio.get_writer(str(out_path), fps=args.fps, codec="libx264", quality=8)

    grasps = 0
    successes = 0
    for ep in range(args.n_episodes):
        obs, info = env.reset(seed=args.seed + ep)
        ep_return = 0.0
        ep_grasped = False
        for t in range(args.max_episode_steps):
            action = agent.act(obs["state"], deterministic=args.deterministic)
            obs, r, term, trunc, info = env.step(action)
            ep_return += float(r)
            if info.get("reward_components", {}).get("is_grasped", 0) > 0.5:
                ep_grasped = True

            # Render & write frame
            frame = env.render()
            if hasattr(frame, "cpu"):
                frame = frame.cpu().numpy()
            if frame.ndim == 4:
                frame = frame[0]
            if frame.dtype != np.uint8:
                frame = (frame * 255).clip(0, 255).astype(np.uint8) if frame.max() <= 1 else frame.astype(np.uint8)
            writer.append_data(frame)

            if term or trunc:
                break
        ep_success = info.get("handoff_success", False)
        if ep_success:
            successes += 1
        if ep_grasped:
            grasps += 1
        print(f"  Ep {ep+1}: steps={t+1} return={ep_return:.2f} grasped={ep_grasped} success={ep_success}")

    writer.close()
    print(f"\n=== Summary: {grasps}/{args.n_episodes} grasps, {successes}/{args.n_episodes} handoff ===")
    print(f"Saved video: {out_path}")
    env.close()


if __name__ == "__main__":
    main()
