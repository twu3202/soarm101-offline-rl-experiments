"""Pure SAC in ManiSkill3 SO-100 handoff env.

Path A from the design doc — no SmolVLA, no residual, no prior demos. SAC trained
from scratch in sim using state observations + RND intrinsic motivation.

Why this path: explore_smolvla_in_sim.py probe showed SmolVLA produces 0/10 grasps in
sim due to coord-system mismatch (sim uses pd_joint_target_delta_pos in [-1,1], SmolVLA
outputs absolute normalized [-100, +100] positions). Residual on top of broken base is
pointless. Pure SAC sidesteps the issue.

Usage:
    cd D:\\soarm101\\rl_sac
    python train.py --num_episodes 500 --max_episode_steps 200 \\
        --out_dir D:\\soarm101\\rl_sac\\runs\\v0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from env import make_env
from sac import SACAgent
from buffer import ReplayBuffer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="D:\\soarm101\\rl_sac\\runs\\v0")
    ap.add_argument("--num_episodes", type=int, default=500)
    ap.add_argument("--max_episode_steps", type=int, default=200)
    ap.add_argument("--warmup_episodes", type=int, default=5,
                    help="Episodes with random actions before SAC training starts")
    ap.add_argument("--updates_per_step", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--buffer_capacity", type=int, default=200_000)
    ap.add_argument("--save_freq_ep", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rnd_weight", type=float, default=0.5)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "args.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # === Build env ===
    print(f"Building env (max_episode_steps={args.max_episode_steps})...")
    env = make_env(seed=args.seed, dr_enable=True, max_steps=args.max_episode_steps)
    state_dim = 6  # SO-100 has 6 joints
    action_dim = env.action_space.shape[0]
    print(f"  state_dim={state_dim}, action_dim={action_dim}")

    # === Agent + buffer ===
    agent = SACAgent(state_dim=state_dim, action_dim=action_dim, device=device,
                      rnd_weight=args.rnd_weight)
    buf = ReplayBuffer(state_dim=state_dim, action_dim=action_dim,
                        capacity=args.buffer_capacity, device=device)

    print(f"\n===== Pure SAC training =====")
    print(f"  RND weight (exploration): {args.rnd_weight}")
    print(f"  Warmup: {args.warmup_episodes} random episodes")
    print(f"  Then: SAC, {args.updates_per_step} updates/env-step")
    print()

    total_steps = 0
    successes = []
    episode_returns = []
    start_time = time.time()

    for ep in range(args.num_episodes):
        obs, info = env.reset(seed=args.seed + ep)
        done = False
        ep_return = 0.0
        ep_steps = 0
        ep_grasped = False

        while not done:
            # Warmup: random; then SAC
            if ep < args.warmup_episodes:
                action = env.action_space.sample().astype(np.float32)
            else:
                action = agent.act(obs["state"])

            next_obs, reward, term, trunc, info = env.step(action)
            ep_return += float(reward)
            ep_steps += 1
            done_flag = bool(term)

            buf.add(state=obs["state"], action=action, reward=reward,
                    next_state=next_obs["state"], done=done_flag)

            # SAC update
            if ep >= args.warmup_episodes and len(buf) > args.batch_size:
                for _ in range(args.updates_per_step):
                    batch = buf.sample(args.batch_size)
                    logs = agent.update(batch)
                    if total_steps % 200 == 0:
                        print(f"  step {total_steps}: critic={logs['critic_loss']:.3f} "
                              f"actor={logs['actor_loss']:.3f} alpha={logs['alpha']:.3f} "
                              f"intrinsic={logs['intrinsic_mean']:.3f}")

            # Track grasp
            if info.get("reward_components", {}).get("is_grasped", 0) > 0.5:
                ep_grasped = True

            obs = next_obs
            total_steps += 1
            done = term or trunc

        success = info.get("handoff_success", False)
        successes.append(success)
        episode_returns.append(ep_return)

        recent20_success = float(np.mean(successes[-20:]))
        recent20_return = float(np.mean(episode_returns[-20:]))
        elapsed_min = (time.time() - start_time) / 60
        print(f"[Ep {ep+1}/{args.num_episodes}] steps={ep_steps} return={ep_return:.2f} "
              f"grasped={ep_grasped} success={success} "
              f"recent20_success={recent20_success:.0%} recent20_return={recent20_return:.2f} "
              f"elapsed={elapsed_min:.1f}min")

        if (ep + 1) % args.save_freq_ep == 0 or ep == args.num_episodes - 1:
            ckpt_path = out_dir / f"sac_ep{ep+1:05d}.pt"
            torch.save({
                "actor": agent.actor.state_dict(),
                "critic": agent.critic.state_dict(),
                "rnd_predictor": agent.rnd.predictor.state_dict(),
                "log_alpha": agent.log_alpha,
                "episode": ep + 1,
                "successes": successes,
                "returns": episode_returns,
                "total_steps": total_steps,
            }, ckpt_path)
            print(f"  Saved ckpt: {ckpt_path}")

    print("\n===== Training done =====")
    print(f"Total env steps: {total_steps}")
    print(f"Total wall time: {(time.time()-start_time)/60:.1f} min")
    print(f"Final success rate (last 20): {np.mean(successes[-20:]):.0%}")
    env.close()


if __name__ == "__main__":
    main()
