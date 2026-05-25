"""Compute NLL + jitter + chunk MSE for Residual IQL ckpt.

Computes both:
  - SmolVLA alone (as baseline): MSE/MAE of base_action vs demo_action
  - Residual IQL (total = base + residual): MSE/MAE/NLL/σ/jitter

NLL is computed on residual_target (the small correction the residual policy
should output). This is comparable across residual_fraction values via the
constant log-Jacobian shift, but absolute values may differ from rl_iql ckpts
that operate on full actions — so we compute jitter on TOTAL actions (which IS
directly comparable across all variants).

Output: NLL summary + JSON dump for plotting.

Usage:
    python compute_nll_residual.py [--step 400000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# Use Normalizer from rl_iql
sys.path.insert(0, str(Path(__file__).parent.parent / "rl_iql"))
sys.path.insert(0, str(Path(__file__).parent))
from iql import GaussianActor, Normalizer  # noqa: E402
from residual_iql import ResidualNormalizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",
                    default=r"D:\soarm101\rl_residual\runs\residual_iql_v1\residual_iql_step0400000.pt")
    ap.add_argument("--transitions",
                    default=r"D:\soarm101\rl_residual\transitions_residual.npz")
    ap.add_argument("--holdout_seed", type=int, default=42)
    ap.add_argument("--n_holdout", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # === Load data ===
    print(f"\nLoading {args.transitions}")
    d = np.load(args.transitions)
    state = d["state"].astype(np.float32)
    action = d["action"].astype(np.float32)
    base_action = d["base_action"].astype(np.float32)
    episode_id = d["episode_id"]
    frame_idx = d["frame_idx"]
    state_dim, action_dim = state.shape[1], action.shape[1]
    print(f"  N={len(state)}  state_dim={state_dim}  action_dim={action_dim}")

    # Reproduce holdout split (same seed used in train_residual_iql)
    rng = np.random.default_rng(args.holdout_seed)
    unique_eps = np.unique(episode_id)
    rng.shuffle(unique_eps)
    holdout_set = set(unique_eps[:args.n_holdout].tolist())
    is_holdout = np.array([e in holdout_set for e in episode_id])
    ho_idx = np.where(is_holdout)[0]
    print(f"  holdout N={len(ho_idx)} (eps {sorted(holdout_set)})")

    # === Load ckpt ===
    print(f"\nLoading ckpt: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    ckpt_args = ckpt["args"]
    residual_fraction = ckpt_args["residual_fraction"]
    hidden_dim = ckpt_args.get("hidden_dim", 256)
    n_hidden = ckpt_args.get("n_hidden", 2)
    dropout = ckpt_args.get("dropout", 0.0)
    print(f"  step={ckpt['step']}  residual_fraction={residual_fraction}")

    n = ckpt["normalizer"]
    normalizer = ResidualNormalizer(n["state_mean"], n["state_std"],
                                     n["action_min"], n["action_max"], device=device)

    # Actor input = state + base_action
    actor = GaussianActor(state_dim + action_dim, action_dim,
                          hidden_dim=hidden_dim, n_hidden=n_hidden,
                          dropout=dropout).to(device).eval()
    actor.load_state_dict(ckpt["agent"]["actor"])

    # === Evaluate ===
    ho_state = torch.as_tensor(state[ho_idx], device=device)
    ho_action = torch.as_tensor(action[ho_idx], device=device)
    ho_base = torch.as_tensor(base_action[ho_idx], device=device)
    ho_ep_id = episode_id[ho_idx]
    ho_frame_idx = frame_idx[ho_idx]

    s_norm = normalizer.norm_state(ho_state)
    base_norm = normalizer.norm_action(ho_base)
    demo_norm = normalizer.norm_action(ho_action)
    residual_target = ((demo_norm - base_norm) / residual_fraction).clamp(-0.999, 0.999)

    # === Compute predictions ===
    with torch.no_grad():
        actor_in = torch.cat([s_norm, base_norm], dim=-1)
        mean_pred, log_std_pred = actor(actor_in)
        residual_pred = torch.tanh(mean_pred)  # in [-1, 1]
        total_norm = (base_norm + residual_fraction * residual_pred).clamp(-1.0, 1.0)
        total_raw = normalizer.denorm_action(total_norm)

        # NLL on residual target (the natural quantity for residual actor)
        log_prob = actor.log_prob(actor_in, residual_target)
        nll_per_sample = -log_prob

    # === Metrics: SmolVLA baseline (no residual) ===
    base_mse = (base_norm - demo_norm).pow(2).mean().item()
    base_mae = (ho_base - ho_action).abs().mean().item()

    # === Metrics: Residual IQL (with residual) ===
    total_mse = (total_norm - demo_norm).pow(2).mean().item()
    total_mae = (total_raw - ho_action).abs().mean().item()
    sigma_mean = log_std_pred.exp().mean().item()
    nll_mean = nll_per_sample.mean().item()
    nll_median = nll_per_sample.median().item()

    # === Jitter on TOTAL actions (comparable to other variants) ===
    pred_jitter_buf, demo_jitter_buf = [], []
    for ep in np.unique(ho_ep_id):
        mask = ho_ep_id == ep
        if mask.sum() < 2:
            continue
        idx = np.where(mask)[0]
        order = np.argsort(ho_frame_idx[idx])
        sorted_idx = idx[order]
        total_ep = total_norm[sorted_idx].cpu().numpy()
        demo_ep = demo_norm[sorted_idx].cpu().numpy()
        pred_jitter_buf.append(np.sum((total_ep[1:] - total_ep[:-1])**2, axis=1).mean())
        demo_jitter_buf.append(np.sum((demo_ep[1:] - demo_ep[:-1])**2, axis=1).mean())
    pred_jitter = float(np.mean(pred_jitter_buf))
    demo_jitter = float(np.mean(demo_jitter_buf))
    jitter_ratio = pred_jitter / demo_jitter if demo_jitter > 0 else float("nan")

    # === Chunk MSE ===
    CHUNK = 8
    chunk_mses = []
    for ep in np.unique(ho_ep_id):
        idx = np.where(ho_ep_id == ep)[0]
        order = np.argsort(ho_frame_idx[idx])
        sorted_idx = idx[order]
        if len(sorted_idx) < CHUNK:
            continue
        total_ep = total_norm[sorted_idx].cpu().numpy()
        demo_ep = demo_norm[sorted_idx].cpu().numpy()
        per_frame_mse = ((total_ep - demo_ep)**2).mean(-1)
        for start in range(len(per_frame_mse) - CHUNK + 1):
            chunk_mses.append(per_frame_mse[start:start+CHUNK].mean())
    chunk_mse_8 = float(np.mean(chunk_mses))

    # === Also jitter for SmolVLA-base alone ===
    base_pred_jitter_buf = []
    for ep in np.unique(ho_ep_id):
        mask = ho_ep_id == ep
        if mask.sum() < 2:
            continue
        idx = np.where(mask)[0]
        order = np.argsort(ho_frame_idx[idx])
        sorted_idx = idx[order]
        base_ep = base_norm[sorted_idx].cpu().numpy()
        base_pred_jitter_buf.append(np.sum((base_ep[1:] - base_ep[:-1])**2, axis=1).mean())
    base_jitter = float(np.mean(base_pred_jitter_buf))
    base_jitter_ratio = base_jitter / demo_jitter

    # === Report ===
    print("\n========== Residual IQL @ step", ckpt["step"], "==========")
    print(f"Residual fraction: {residual_fraction}")
    print(f"\n-- SmolVLA-base alone (no residual) --")
    print(f"  MSE_norm:     {base_mse:.5f}")
    print(f"  MAE_raw:      {base_mae:.3f}°")
    print(f"  jitter ratio: {base_jitter_ratio:.3f}× demo")
    print(f"\n-- Residual IQL (base + residual) --")
    print(f"  MSE_norm:     {total_mse:.5f}  ({(base_mse-total_mse)/base_mse*100:+.1f}% vs base)")
    print(f"  MAE_raw:      {total_mae:.3f}°  ({base_mae-total_mae:+.3f}° vs base)")
    print(f"  NLL_mean:     {nll_mean:.3f}")
    print(f"  NLL_median:   {nll_median:.3f}")
    print(f"  σ_mean:       {sigma_mean:.4f}")
    print(f"  pred_jitter:  {pred_jitter:.5f}")
    print(f"  demo_jitter:  {demo_jitter:.5f}")
    print(f"  jitter ratio: {jitter_ratio:.3f}× demo")
    print(f"  chunk_MSE_8:  {chunk_mse_8:.5f}")

    # Save to JSON for the 5-way plot
    out = {
        "name": "Residual IQL v1",
        "step": int(ckpt["step"]),
        "residual_fraction": residual_fraction,
        # Base alone
        "base_mse_norm": base_mse,
        "base_mae_raw": base_mae,
        "base_jitter_ratio": base_jitter_ratio,
        # Residual IQL totals
        "mse_norm": total_mse,
        "mae_raw": total_mae,
        "nll_mean": nll_mean,
        "nll_median": nll_median,
        "sigma_mean": sigma_mean,
        "pred_jitter": pred_jitter,
        "demo_jitter": demo_jitter,
        "jitter_ratio": jitter_ratio,
        "chunk_mse_8": chunk_mse_8,
    }
    out_path = Path(r"D:\soarm101\rl_residual\runs\residual_iql_v1\residual_eval.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
