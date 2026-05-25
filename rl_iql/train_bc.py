"""Behavior Cloning baseline — apples-to-apples comparison vs IQL.

Same actor architecture (GaussianActor from iql.py), same normalization, same
train/holdout split, same eval metric. Difference: no Q, no V, no AWR weighting —
just maximum-likelihood (or MSE) on demo actions.

Hypothesis to test:
  If IQL's eval MSE ≈ BC's eval MSE → IQL has degenerated to BC (AWR weights ≈ 1)
  If IQL ≪ BC → IQL is providing genuine improvement via Q-weighted regression

Usage:
    cd D:\\soarm101\\rl_iql
    python train_bc.py --transitions D:\\soarm101\\rl_iql\\relabeled_state_v1\\transitions.npz \\
        --out_dir D:\\soarm101\\rl_iql\\runs\\bc_state_v1 \\
        --num_steps 500000 --batch_size 256 --loss mle
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from iql import GaussianActor, Normalizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transitions",
                    default=r"D:\soarm101\rl_iql\relabeled_state_v1\transitions.npz")
    ap.add_argument("--out_dir", default=r"D:\soarm101\rl_iql\runs\bc_state_v1")
    ap.add_argument("--num_steps", type=int, default=500_000)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--save_freq", type=int, default=50_000)
    ap.add_argument("--log_freq", type=int, default=5_000)
    ap.add_argument("--eval_freq", type=int, default=10_000)
    ap.add_argument("--holdout_eps", type=int, default=10)
    ap.add_argument("--loss", default="mle", choices=["mle", "mse"],
                    help="mle=neg log likelihood (matches IQL actor loss); mse=tanh(mean) vs action L2")
    ap.add_argument("--actor_lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)  # SAME seed as IQL for fair holdout split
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

    # === Load + split (SAME logic as train_iql.py for apples-to-apples) ===
    print(f"Loading {args.transitions}")
    data = np.load(args.transitions)
    state = data["state"].astype(np.float32)
    action = data["action"].astype(np.float32)
    episode_id = data["episode_id"]
    state_dim, action_dim = state.shape[1], action.shape[1]
    N = len(state)
    print(f"  N={N}  state_dim={state_dim}  action_dim={action_dim}")

    rng = np.random.default_rng(args.seed)
    unique_eps = np.unique(episode_id)
    rng.shuffle(unique_eps)
    holdout_eps_set = set(unique_eps[:args.holdout_eps].tolist())
    is_holdout = np.array([e in holdout_eps_set for e in episode_id])
    train_idx = np.where(~is_holdout)[0]
    eval_idx = np.where(is_holdout)[0]
    print(f"  train: {len(train_idx)}  eval: {len(eval_idx)}")

    state_mean = state[train_idx].mean(0)
    state_std = state[train_idx].std(0)
    action_min = action[train_idx].min(0)
    action_max = action[train_idx].max(0)
    normalizer = Normalizer(state_mean, state_std, action_min, action_max, device=device)

    state_t = torch.as_tensor(state, device=device)
    action_t = torch.as_tensor(action, device=device)
    train_idx_t = torch.as_tensor(train_idx, dtype=torch.long, device=device)
    eval_idx_t = torch.as_tensor(eval_idx, dtype=torch.long, device=device)

    # === Actor only ===
    actor = GaussianActor(state_dim, action_dim).to(device)
    opt = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    print(f"  actor params: {sum(p.numel() for p in actor.parameters()):,}")

    def sample_batch(idx_tensor, bs):
        i = torch.randint(0, len(idx_tensor), (bs,), device=device)
        sel = idx_tensor[i]
        return state_t[sel], action_t[sel]

    @torch.no_grad()
    def eval_action_mse():
        s = state_t[eval_idx_t]
        a = action_t[eval_idx_t]
        s_norm = normalizer.norm_state(s)
        mean_norm, _ = actor(s_norm)
        a_pred_norm = torch.tanh(mean_norm)
        a_norm = normalizer.norm_action(a)
        mse_norm = (a_pred_norm - a_norm).pow(2).mean().item()
        a_pred_raw = normalizer.denorm_action(a_pred_norm)
        mae_raw = (a_pred_raw - a).abs().mean().item()
        return mse_norm, mae_raw

    print(f"\n===== BC training ({args.num_steps} steps, batch {args.batch_size}, loss={args.loss}) =====")
    start_t = time.time()
    history = {"step": [], "loss": [], "eval_step": [], "eval_mse_norm": [], "eval_mae_raw": []}

    for step in range(1, args.num_steps + 1):
        s, a = sample_batch(train_idx_t, args.batch_size)
        s_norm = normalizer.norm_state(s)
        a_norm = normalizer.norm_action(a)

        if args.loss == "mle":
            # Maximum likelihood (matches IQL actor loss when AWR weight=1)
            log_prob = actor.log_prob(s_norm, a_norm)
            loss = -log_prob.mean()
        else:  # mse
            mean_norm, _ = actor(s_norm)
            a_pred = torch.tanh(mean_norm)
            loss = F.mse_loss(a_pred, a_norm)

        opt.zero_grad()
        loss.backward()
        opt.step()

        history.setdefault("_loss_buf", []).append(loss.item())

        if step % args.log_freq == 0:
            elapsed = time.time() - start_t
            rate = step / elapsed
            avg_loss = float(np.mean(history["_loss_buf"][-args.log_freq:]))
            print(f"[{step:>7}/{args.num_steps}] loss={avg_loss:.4f}  "
                  f"{rate:.0f} steps/s  elapsed={elapsed/60:.1f}min  "
                  f"ETA={(args.num_steps-step)/rate/60:.1f}min")
            history["step"].append(step)
            history["loss"].append(avg_loss)

        if step % args.eval_freq == 0:
            mse, mae = eval_action_mse()
            history["eval_step"].append(step)
            history["eval_mse_norm"].append(mse)
            history["eval_mae_raw"].append(mae)
            print(f"  [eval @ {step}] holdout MSE (norm)={mse:.5f}  MAE (raw)={mae:.3f}")

        if step % args.save_freq == 0 or step == args.num_steps:
            ckpt_path = out_dir / f"bc_step{step:07d}.pt"
            history.pop("_loss_buf", None)  # don't bloat ckpt
            torch.save({
                "actor": actor.state_dict(),
                "step": step,
                "args": vars(args),
                "normalizer": {
                    "state_mean": state_mean, "state_std": state_std,
                    "action_min": action_min, "action_max": action_max,
                },
                "history": history,
            }, ckpt_path)
            print(f"  saved {ckpt_path}")

    final_path = out_dir / "bc_final.pt"
    history.pop("_loss_buf", None)
    torch.save({
        "actor": actor.state_dict(),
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
        best_i = int(np.argmin(history["eval_mse_norm"]))
        print(f"Best MSE: {history['eval_mse_norm'][best_i]:.5f} @ step {history['eval_step'][best_i]}")
        print(f"Last MSE: {history['eval_mse_norm'][-1]:.5f}")


if __name__ == "__main__":
    main()
