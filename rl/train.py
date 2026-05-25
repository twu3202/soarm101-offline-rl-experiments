"""Residual SAC training loop on ManiSkill3 SO-100 handoff env.

Pipeline:
    1. Build env + frozen SmolVLA + Residual SAC agent + RLPD buffer
    2. Load prior demos from user's LeRobot dataset
    3. Rollout loop:
         - SmolVLA produces a_base
         - Residual SAC produces final action
         - Step env, get reward, push to online buffer
         - Every N steps: sample RLPD batch, update agent
    4. Periodically save checkpoint + log metrics

Usage:
    python train.py \
        --smolvla_path D:\\soarm101\\outputs\\smolvla_napkin_v2\\checkpoints\\160000\\pretrained_model \
        --demo_repo_id Twu31/so101_hand_blue_napkin \
        --num_episodes 500 \
        --updates_per_step 2 \
        --out_dir D:\\soarm101\\rl\\runs\\v0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Project imports
sys.path.insert(0, str(Path(__file__).parent))
from env import make_env
from residual_sac import ResidualSACAgent, RESIDUAL_SCALE
from rlpd_buffer import RLPDBuffer, load_lerobot_demos_for_rlpd


def get_base_action_from_smolvla(smolvla, obs_dict, device):
    """Convert env obs → SmolVLA input → action in sim's [-1,1] space.

    SmolVLA outputs in normalized [-100, +100]; sim expects [-1, +1]. Scale by /100.
    Also: SmolVLA expects images and task string — we feed dummies if env returns None.

    NOTE: there's a known coord-system mismatch (sim uses pd_joint_target_delta_pos,
    SmolVLA was trained on absolute normalized positions). For residual mode this means
    base_action is suboptimal but residual can compensate. See explore_smolvla_in_sim.py
    for the empirical probe (0/10 grasps in sim) — residual still has to learn most of
    the task. For pure SAC without SmolVLA, see D:\\soarm101\\rl_sac\\.
    """
    state_np = obs_dict["state"]
    state = torch.tensor(state_np, dtype=torch.float32, device=device).unsqueeze(0)

    # If env produced images (rgb arrays), convert to tensor; else create dummies
    def to_image_tensor(rgb_arr):
        if rgb_arr is None:
            return torch.zeros(1, 3, 224, 224, device=device)
        if hasattr(rgb_arr, "cpu"):
            rgb_arr = rgb_arr.cpu().numpy()
        if rgb_arr.dtype != np.float32:
            rgb_arr = rgb_arr.astype(np.float32) / 255.0
        t = torch.from_numpy(rgb_arr).permute(2, 0, 1).unsqueeze(0).to(device)
        return t

    img_h = to_image_tensor(obs_dict.get("image_handeye"))
    img_f = to_image_tensor(obs_dict.get("image_front"))

    policy_obs = {
        "observation.state": state,
        "observation.images.handeye": img_h,
        "observation.images.front": img_f,
        "task": ["Hand me the blue napkin"],
    }
    with torch.no_grad():
        action = smolvla.select_action(policy_obs).squeeze(0).cpu().numpy()
    # Normalize from [-100, +100] (SmolVLA normalized) to [-1, +1] (sim action_space)
    return np.clip(action / 100.0, -1.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smolvla_path", required=True,
                    help="Path to SmolVLA checkpoint (frozen base policy)")
    ap.add_argument("--demo_repo_id", default="Twu31/so101_hand_blue_napkin",
                    help="LeRobot dataset repo_id for prior demos (RLPD)")
    ap.add_argument("--out_dir", default="D:\\soarm101\\rl\\runs\\v0")
    ap.add_argument("--num_episodes", type=int, default=500,
                    help="Total episodes to train for")
    ap.add_argument("--max_episode_steps", type=int, default=200)
    ap.add_argument("--warmup_episodes", type=int, default=10,
                    help="Episodes with pure SmolVLA before residual training begins")
    ap.add_argument("--updates_per_step", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--save_freq_ep", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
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
    print("Building env...")
    env = make_env(seed=args.seed, dr_enable=True, max_steps=args.max_episode_steps)
    state_dim = env.observation_space["state"].shape[0] if isinstance(env.observation_space, dict) else 6
    action_dim = env.action_space.shape[0]
    print(f"  state_dim={state_dim}, action_dim={action_dim}")

    # === Load frozen SmolVLA ===
    print(f"Loading SmolVLA from {args.smolvla_path}")
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    smolvla = SmolVLAPolicy.from_pretrained(args.smolvla_path).to(device).eval()
    for p in smolvla.parameters():
        p.requires_grad = False
    print(f"  SmolVLA frozen: {sum(p.numel() for p in smolvla.parameters())/1e6:.0f}M params")

    # === Agent + buffer ===
    agent = ResidualSACAgent(state_dim=state_dim, action_dim=action_dim, device=device)
    buf = RLPDBuffer(state_dim=state_dim, action_dim=action_dim, device=device)

    # === Load prior demos ===
    print(f"Loading prior demos from {args.demo_repo_id}...")
    demos = load_lerobot_demos_for_rlpd(args.demo_repo_id, max_episodes=50)  # cap for speed
    buf.load_prior_demos(demos)

    # === Training loop ===
    print("\n===== Starting training =====")
    total_steps = 0
    successes = []
    episode_returns = []

    for ep in range(args.num_episodes):
        smolvla.reset()
        obs, info = env.reset(seed=args.seed + ep)
        done = False
        ep_return = 0.0
        ep_steps = 0
        ep_components = {}

        while not done:
            # Base action from SmolVLA
            base_action = get_base_action_from_smolvla(smolvla, obs, device)
            # Final action via residual
            if ep < args.warmup_episodes:
                final_action = base_action  # warmup: pure SmolVLA, build initial online buffer
            else:
                final_action = agent.act(obs["state"], base_action)

            # Step env
            next_obs, reward, term, trunc, info = env.step(final_action)
            ep_return += float(reward)
            ep_steps += 1
            done_flag = bool(term)  # don't bootstrap from time-truncation

            # Push to online buffer
            buf.add_online(
                state=obs["state"],
                action=final_action,
                reward=reward,
                next_state=next_obs["state"],
                done=done_flag,
                base_action=base_action,
            )

            # SAC update
            if ep >= args.warmup_episodes and len(buf) > args.batch_size:
                for _ in range(args.updates_per_step):
                    batch = buf.sample(args.batch_size)
                    logs = agent.update(batch)
                    if total_steps % 100 == 0:
                        print(f"  step {total_steps}: critic={logs['critic_loss']:.3f} "
                              f"actor={logs['actor_loss']:.3f} alpha={logs['alpha']:.3f} "
                              f"intrinsic={logs['intrinsic_mean']:.3f}")

            obs = next_obs
            total_steps += 1
            done = term or trunc

            # Accumulate reward components
            for k, v in info.get("reward_components", {}).items():
                ep_components[k] = ep_components.get(k, 0) + float(v)

        # Episode end
        success = info.get("handoff_success", False)
        successes.append(success)
        episode_returns.append(ep_return)

        recent_success = float(np.mean(successes[-20:]))
        recent_return = float(np.mean(episode_returns[-20:]))
        print(f"[Ep {ep+1}/{args.num_episodes}] steps={ep_steps} return={ep_return:.2f} "
              f"success={success} recent20_success={recent_success:.0%} recent20_return={recent_return:.2f}")

        # Save checkpoint
        if (ep + 1) % args.save_freq_ep == 0 or ep == args.num_episodes - 1:
            ckpt_path = out_dir / f"residual_sac_ep{ep+1:05d}.pt"
            torch.save({
                "actor": agent.actor.state_dict(),
                "critic": agent.critic.state_dict(),
                "rnd_predictor": agent.rnd.predictor.state_dict(),
                "log_alpha": agent.log_alpha,
                "episode": ep + 1,
                "successes": successes,
                "returns": episode_returns,
            }, ckpt_path)
            print(f"  Saved ckpt: {ckpt_path}")

    print("\n===== Training done =====")
    print(f"Final success rate (last 20): {np.mean(successes[-20:]):.0%}")
    env.close()


if __name__ == "__main__":
    main()
