"""IQL training loop on state-relabeled SO-ARM101 transitions.

Loads transitions.npz, splits 90/10 train/holdout for action-MSE eval, computes
state/action normalization stats, trains IQL for N steps, saves ckpts.

Usage:
    cd D:\\soarm101\\rl_iql
    python train_iql.py --transitions D:\\soarm101\\rl_iql\\relabeled_state_v1\\transitions.npz \\
        --out_dir D:\\soarm101\\rl_iql\\runs\\iql_state_v1 \\
        --num_steps 500000 --batch_size 256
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
from iql import IQLAgent, Normalizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transitions",
                    default=r"D:\soarm101\rl_iql\relabeled_state_v1\transitions.npz")
    ap.add_argument("--out_dir", default=r"D:\soarm101\rl_iql\runs\iql_state_v1")
    ap.add_argument("--num_steps", type=int, default=500_000)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--save_freq", type=int, default=25_000)
    ap.add_argument("--log_freq", type=int, default=1_000)
    ap.add_argument("--eval_freq", type=int, default=5_000)
    ap.add_argument("--holdout_eps", type=int, default=10,
                    help="Episodes (by id) reserved for holdout action-MSE eval")
    ap.add_argument("--expectile", type=float, default=0.7)
    ap.add_argument("--temperature", type=float, default=3.0)
    ap.add_argument("--discount", type=float, default=0.99)
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--n_hidden", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="Dropout in MLP hidden layers. Try 0.1-0.3 for high-dim inputs.")
    ap.add_argument("--weight_decay", type=float, default=0.0,
                    help="AdamW weight decay. Try 1e-5 to 1e-3 for high-dim inputs.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "args.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    device = args.device if torch.cuda.is_available() else "cpu"
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"Device: {device}")

    # === Load transitions ===
    print(f"Loading {args.transitions}")
    data = np.load(args.transitions)
    state = data["state"].astype(np.float32)
    action = data["action"].astype(np.float32)
    reward = data["reward"].astype(np.float32)
    next_state = data["next_state"].astype(np.float32)
    done = data["done"].astype(np.float32)
    episode_id = data["episode_id"]
    N = len(state)
    state_dim = state.shape[1]
    action_dim = action.shape[1]
    print(f"  N={N}  state_dim={state_dim}  action_dim={action_dim}")
    print(f"  reward: mean={reward.mean():.4f} std={reward.std():.4f} "
          f"min={reward.min():.3f} max={reward.max():.3f}")

    # === Hold-out split by episode_id (no leakage between train/eval) ===
    rng = np.random.default_rng(args.seed)
    unique_eps = np.unique(episode_id)
    rng.shuffle(unique_eps)
    holdout_eps_set = set(unique_eps[:args.holdout_eps].tolist())
    is_holdout = np.array([e in holdout_eps_set for e in episode_id])
    train_idx = np.where(~is_holdout)[0]
    eval_idx = np.where(is_holdout)[0]
    print(f"  train: {len(train_idx)}  eval: {len(eval_idx)}  "
          f"(holdout eps: {sorted(holdout_eps_set)[:5]}...{len(holdout_eps_set)} total)")

    # === Normalization stats (from TRAIN ONLY) ===
    state_mean = state[train_idx].mean(0)
    state_std = state[train_idx].std(0)
    action_min = action[train_idx].min(0)
    action_max = action[train_idx].max(0)
    print(f"  state mean: {state_mean.round(2).tolist()}")
    print(f"  state std:  {state_std.round(2).tolist()}")
    print(f"  action min: {action_min.round(2).tolist()}")
    print(f"  action max: {action_max.round(2).tolist()}")

    normalizer = Normalizer(state_mean, state_std, action_min, action_max, device=device)

    # === Move all data to GPU (small, ~few MB) ===
    state_t = torch.as_tensor(state, device=device)
    action_t = torch.as_tensor(action, device=device)
    reward_t = torch.as_tensor(reward, device=device)
    next_state_t = torch.as_tensor(next_state, device=device)
    done_t = torch.as_tensor(done, device=device)
    train_idx_t = torch.as_tensor(train_idx, dtype=torch.long, device=device)
    eval_idx_t = torch.as_tensor(eval_idx, dtype=torch.long, device=device)
    print(f"  GPU memory after data load: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # === Agent ===
    agent = IQLAgent(state_dim, action_dim, normalizer=normalizer, device=device,
                     expectile=args.expectile, temperature=args.temperature,
                     discount=args.discount, hidden_dim=args.hidden_dim,
                     n_hidden=args.n_hidden, dropout=args.dropout,
                     weight_decay=args.weight_decay)
    n_params = (sum(p.numel() for p in agent.actor.parameters())
                + sum(p.numel() for p in agent.critic.parameters())
                + sum(p.numel() for p in agent.value.parameters()))
    print(f"  total params (actor+twin_critic+value): {n_params:,}")
    print(f"  regularization: dropout={args.dropout}  weight_decay={args.weight_decay}")

    def sample_batch(idx_tensor, batch_size):
        i = torch.randint(0, len(idx_tensor), (batch_size,), device=device)
        sel = idx_tensor[i]
        return {
            "state": state_t[sel],
            "action": action_t[sel],
            "reward": reward_t[sel],
            "next_state": next_state_t[sel],
            "done": done_t[sel],
        }

    @torch.no_grad()
    def eval_action_mse():
        """Mean squared error between policy mean action and demo action on holdout."""
        s = state_t[eval_idx_t]
        a = action_t[eval_idx_t]
        s_norm = normalizer.norm_state(s)
        mean_norm, _ = agent.actor(s_norm)
        a_pred_norm = torch.tanh(mean_norm)
        a_norm = normalizer.norm_action(a)
        mse = (a_pred_norm - a_norm).pow(2).mean().item()
        # Also report in raw action units
        a_pred_raw = normalizer.denorm_action(a_pred_norm)
        mae_raw = (a_pred_raw - a).abs().mean().item()
        return mse, mae_raw

    # === Training loop ===
    print(f"\n===== IQL training ({args.num_steps} steps, batch {args.batch_size}) =====")
    print(f"  expectile={args.expectile}  temperature={args.temperature}  discount={args.discount}")
    start_t = time.time()
    log_accum = {}

    history = {"step": [], "value_loss": [], "critic_loss": [], "actor_loss": [],
               "q_mean": [], "v_mean": [], "adv_mean": [], "weights_mean": [],
               "eval_step": [], "eval_mse_norm": [], "eval_mae_raw": []}

    for step in range(1, args.num_steps + 1):
        batch = sample_batch(train_idx_t, args.batch_size)
        logs = agent.update(batch)
        for k, v in logs.items():
            log_accum.setdefault(k, []).append(v)

        if step % args.log_freq == 0:
            elapsed = time.time() - start_t
            rate = step / elapsed
            avg = {k: float(np.mean(v[-args.log_freq:])) for k, v in log_accum.items()}
            print(f"[{step:>7}/{args.num_steps}] "
                  f"V={avg['value_loss']:.3f} Q={avg['critic_loss']:.3f} "
                  f"π={avg['actor_loss']:.3f} Q_avg={avg['q_mean']:.3f} "
                  f"V_avg={avg['v_mean']:.3f} adv={avg['adv_mean']:.3f} "
                  f"w_mean={avg['weights_mean']:.2f} | "
                  f"{rate:.0f} steps/s | "
                  f"{elapsed/60:.1f}min | ETA {(args.num_steps-step)/rate/60:.1f}min")
            history["step"].append(step)
            for k in ["value_loss", "critic_loss", "actor_loss",
                      "q_mean", "v_mean", "adv_mean", "weights_mean"]:
                history[k].append(avg[k])

        if step % args.eval_freq == 0:
            mse, mae = eval_action_mse()
            history["eval_step"].append(step)
            history["eval_mse_norm"].append(mse)
            history["eval_mae_raw"].append(mae)
            print(f"  [eval @ {step}] holdout action MSE (norm)={mse:.4f} "
                  f"MAE (raw)={mae:.3f}")

        if step % args.save_freq == 0 or step == args.num_steps:
            ckpt_path = out_dir / f"iql_step{step:07d}.pt"
            torch.save({
                "agent": agent.state_dict(),
                "step": step,
                "args": vars(args),
                "normalizer": {
                    "state_mean": state_mean, "state_std": state_std,
                    "action_min": action_min, "action_max": action_max,
                },
                "history": history,
            }, ckpt_path)
            print(f"  saved {ckpt_path}")

    # === Final save + summary ===
    final_path = out_dir / "iql_final.pt"
    torch.save({
        "agent": agent.state_dict(),
        "step": args.num_steps,
        "args": vars(args),
        "normalizer": {
            "state_mean": state_mean, "state_std": state_std,
            "action_min": action_min, "action_max": action_max,
        },
        "history": history,
    }, final_path)
    print(f"\nSaved final: {final_path}")
    print(f"Total time: {(time.time()-start_t)/60:.1f} min")
    if history["eval_step"]:
        print(f"Final eval action MSE (norm): {history['eval_mse_norm'][-1]:.4f}")
        print(f"Final eval action MAE (raw):  {history['eval_mae_raw'][-1]:.3f}")


if __name__ == "__main__":
    main()
