"""Train Residual IQL on transitions_residual.npz.

The actor learns a SMALL residual on top of SmolVLA v2's base action. Critic
evaluates the full (base + residual) action. AWR uses the demo's implied residual
target weighted by advantage.

Compared to vanilla IQL on this dataset:
  - Actor input: state + base_action (so it knows what to modify)
  - Actor output: residual ∈ [-1, 1], scaled by RESIDUAL_FRACTION
  - Critic input: state + total_action (base + scaled residual), same as vanilla IQL
  - The actor inherits SmolVLA's 70% real-arm prior, only learns to fix the 30%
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
from residual_iql import ResidualIQLAgent, ResidualNormalizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transitions",
                    default=r"D:\soarm101\rl_residual\transitions_residual.npz")
    ap.add_argument("--out_dir", default=r"D:\soarm101\rl_residual\runs\residual_iql_v1")
    ap.add_argument("--num_steps", type=int, default=500_000)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--save_freq", type=int, default=50_000)
    ap.add_argument("--log_freq", type=int, default=5_000)
    ap.add_argument("--eval_freq", type=int, default=10_000)
    ap.add_argument("--holdout_eps", type=int, default=10)
    ap.add_argument("--residual_fraction", type=float, default=0.2,
                    help="Max residual size as fraction of action range. 0.1=tight, 0.5=loose.")
    ap.add_argument("--expectile", type=float, default=0.7)
    ap.add_argument("--temperature", type=float, default=3.0)
    ap.add_argument("--discount", type=float, default=0.99)
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--n_hidden", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--weight_decay", type=float, default=0.0)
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

    print(f"\nLoading {args.transitions}")
    d = np.load(args.transitions)
    state = d["state"].astype(np.float32)
    action = d["action"].astype(np.float32)
    base_action = d["base_action"].astype(np.float32)
    base_action_next = d["base_action_next"].astype(np.float32)
    reward = d["reward"].astype(np.float32)
    next_state = d["next_state"].astype(np.float32)
    done = d["done"].astype(np.float32)
    episode_id = d["episode_id"]
    N = len(state)
    state_dim, action_dim = state.shape[1], action.shape[1]
    print(f"  N={N}  state_dim={state_dim}  action_dim={action_dim}")
    print(f"  reward stats: mean={reward.mean():.4f} std={reward.std():.4f}")

    # === Diagnostic: how big are residuals ===
    resid_raw = action - base_action
    print(f"  demo - base: mean L2={np.linalg.norm(resid_raw, axis=1).mean():.2f}  "
          f"max L2={np.linalg.norm(resid_raw, axis=1).max():.2f}")
    action_range = action.max(0) - action.min(0)
    pct = (np.abs(resid_raw).mean(0) / action_range * 100).round(1)
    print(f"  per-dim |residual|/range %: {pct.tolist()}")

    # === Hold-out split (same seed as rl_iql for fair comparison) ===
    rng = np.random.default_rng(args.seed)
    unique_eps = np.unique(episode_id)
    rng.shuffle(unique_eps)
    holdout_eps_set = set(unique_eps[:args.holdout_eps].tolist())
    is_holdout = np.array([e in holdout_eps_set for e in episode_id])
    train_idx = np.where(~is_holdout)[0]
    eval_idx = np.where(is_holdout)[0]
    print(f"  train={len(train_idx)}  eval={len(eval_idx)}  "
          f"(matches rl_iql holdout: eps {sorted(holdout_eps_set)})")

    # === Normalizer (stats from train) ===
    state_mean = state[train_idx].mean(0)
    state_std = state[train_idx].std(0)
    # IMPORTANT: action stats include BOTH demo and base actions
    # (so SmolVLA's outputs also map sanely to [-1, 1])
    all_actions = np.concatenate([action[train_idx], base_action[train_idx]], axis=0)
    action_min = all_actions.min(0)
    action_max = all_actions.max(0)
    print(f"  state mean: {state_mean.round(2).tolist()}")
    print(f"  action_min: {action_min.round(2).tolist()}")
    print(f"  action_max: {action_max.round(2).tolist()}")

    normalizer = ResidualNormalizer(state_mean, state_std, action_min, action_max, device=device)

    # === Move to GPU ===
    state_t = torch.as_tensor(state, device=device)
    action_t = torch.as_tensor(action, device=device)
    base_action_t = torch.as_tensor(base_action, device=device)
    base_action_next_t = torch.as_tensor(base_action_next, device=device)
    reward_t = torch.as_tensor(reward, device=device)
    next_state_t = torch.as_tensor(next_state, device=device)
    done_t = torch.as_tensor(done, device=device)
    train_idx_t = torch.as_tensor(train_idx, dtype=torch.long, device=device)
    eval_idx_t = torch.as_tensor(eval_idx, dtype=torch.long, device=device)

    # === Agent ===
    agent = ResidualIQLAgent(state_dim, action_dim, normalizer=normalizer,
                              residual_fraction=args.residual_fraction,
                              device=device,
                              expectile=args.expectile, temperature=args.temperature,
                              discount=args.discount, hidden_dim=args.hidden_dim,
                              n_hidden=args.n_hidden, dropout=args.dropout,
                              weight_decay=args.weight_decay)
    n_params = (sum(p.numel() for p in agent.actor.parameters())
                + sum(p.numel() for p in agent.critic.parameters())
                + sum(p.numel() for p in agent.value.parameters()))
    print(f"  agent params: {n_params:,}  residual_fraction={args.residual_fraction}")

    def sample_batch(idx_tensor, bs):
        i = torch.randint(0, len(idx_tensor), (bs,), device=device)
        sel = idx_tensor[i]
        return {
            "state": state_t[sel], "action": action_t[sel],
            "base_action": base_action_t[sel],
            "base_action_next": base_action_next_t[sel],
            "reward": reward_t[sel], "next_state": next_state_t[sel],
            "done": done_t[sel],
        }

    @torch.no_grad()
    def eval_total_action_mse():
        """Predict TOTAL action (base + residual) on holdout, compare to demo."""
        s = state_t[eval_idx_t]
        a_demo = action_t[eval_idx_t]
        b = base_action_t[eval_idx_t]
        s_norm = normalizer.norm_state(s)
        b_norm = normalizer.norm_action(b)
        actor_in = torch.cat([s_norm, b_norm], dim=-1)
        mean_pred, _ = agent.actor(actor_in)
        residual = torch.tanh(mean_pred)
        total_norm = (b_norm + args.residual_fraction * residual).clamp(-1.0, 1.0)
        a_norm = normalizer.norm_action(a_demo)
        mse_norm = (total_norm - a_norm).pow(2).mean().item()
        total_raw = normalizer.denorm_action(total_norm)
        mae_raw = (total_raw - a_demo).abs().mean().item()
        # Also: how good is base alone (SmolVLA baseline on holdout)?
        mse_base = (b_norm - a_norm).pow(2).mean().item()
        mae_base = (b - a_demo).abs().mean().item()
        return mse_norm, mae_raw, mse_base, mae_base

    print(f"\n===== Residual IQL training ({args.num_steps} steps) =====")
    print(f"  residual_fraction={args.residual_fraction}  "
          f"expectile={args.expectile}  temperature={args.temperature}")
    start_t = time.time()
    history = {
        "step": [], "value_loss": [], "critic_loss": [], "actor_loss": [],
        "q_mean": [], "v_mean": [], "adv_mean": [], "weights_mean": [],
        "residual_pred_mag": [], "residual_target_mag": [],
        "eval_step": [], "eval_mse_norm": [], "eval_mae_raw": [],
        "eval_mse_base": [], "eval_mae_base": [],
    }
    log_accum = {}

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
                  f"π={avg['actor_loss']:.2f} Q_avg={avg['q_mean']:.2f} "
                  f"adv={avg['adv_mean']:.3f} w={avg['weights_mean']:.2f} "
                  f"r_pred={avg['residual_pred_mag']:.3f} r_target={avg['residual_target_mag']:.3f} | "
                  f"{rate:.0f}/s ETA={(args.num_steps-step)/rate/60:.1f}min")
            history["step"].append(step)
            for k in ["value_loss", "critic_loss", "actor_loss",
                      "q_mean", "v_mean", "adv_mean", "weights_mean",
                      "residual_pred_mag", "residual_target_mag"]:
                history[k].append(avg[k])

        if step % args.eval_freq == 0:
            mse, mae, mse_b, mae_b = eval_total_action_mse()
            history["eval_step"].append(step)
            history["eval_mse_norm"].append(mse)
            history["eval_mae_raw"].append(mae)
            history["eval_mse_base"].append(mse_b)
            history["eval_mae_base"].append(mae_b)
            improvement = (mse_b - mse) / max(mse_b, 1e-9) * 100
            print(f"  [eval @ {step}] total_action MSE={mse:.5f} MAE={mae:.3f}°  |  "
                  f"SmolVLA-base MSE={mse_b:.5f} MAE={mae_b:.3f}°  |  "
                  f"improvement: {improvement:+.1f}%")

        if step % args.save_freq == 0 or step == args.num_steps:
            ckpt_path = out_dir / f"residual_iql_step{step:07d}.pt"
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

    final_path = out_dir / "residual_iql_final.pt"
    torch.save({
        "agent": agent.state_dict(), "step": args.num_steps,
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
        print(f"Best total MSE: {history['eval_mse_norm'][best_i]:.5f} @ step {history['eval_step'][best_i]}")
        print(f"Final SmolVLA-base MSE: {history['eval_mse_base'][-1]:.5f}")
        improvement = (history['eval_mse_base'][best_i] - history['eval_mse_norm'][best_i]) \
                       / max(history['eval_mse_base'][best_i], 1e-9) * 100
        print(f"Best improvement over SmolVLA-base: {improvement:+.1f}%")


if __name__ == "__main__":
    main()
