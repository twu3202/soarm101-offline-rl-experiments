"""Re-evaluate all trained ckpts with NLL + chunk-like metrics.

Why: single-step action MSE penalizes multi-modal predictions unfairly. A policy
that says "could be left or right" (high σ) gets high MSE if forced to commit to
mean(0), even though it's better-calibrated than a deterministic wrong guess.

NLL evaluates the *density* the policy assigns to the demo action:
    NLL = -log π(a_demo | s)
A wide Gaussian centered roughly correctly gets a decent NLL; a narrow Gaussian
on the wrong action gets a terrible NLL.

Additional metrics computed on hold-out:
  - mse_norm       : single-step MSE (for comparison with old plots)
  - mae_raw        : single-step MAE in raw joint units
  - nll_mean       : -log π(a_demo | s), averaged across hold-out (lower=better)
  - sigma_mean     : mean policy std (uncertainty estimate)
  - pred_jitter    : mean ||a_pred(t+1) - a_pred(t)||²  — predicted action smoothness
  - demo_jitter    : mean ||a_demo(t+1) - a_demo(t)||²  — ground-truth smoothness
  - jitter_ratio   : pred_jitter / demo_jitter (>1 means policy more jittery than demos)
  - chunk_mse_8    : average MSE over a sliding window of 8 consecutive frames
                     (since we can't run open-loop without sim, this is the closest
                      we can get to "chunk quality" — checks if MSE is consistent
                      across time, not just at random samples)

Note: chunk_mse here uses REAL next-states (not policy-rolled-out states), so it's
effectively per-step MSE averaged in temporal windows. It tells us about temporal
consistency but NOT about closed-loop drift (which requires a sim).

Usage:
    cd D:\\soarm101\\rl_iql
    python compute_nll.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from iql import GaussianActor, Normalizer


# ====== Ckpt registry ======
# (name, ckpt_path, transitions_path, hidden_dim_override)
# hidden_dim_override: None means use saved args; specify if not in args
CKPTS = [
    ("BC v1",                r"D:\soarm101\rl_iql\runs\bc_state_v1\bc_final.pt",
                              r"D:\soarm101\rl_iql\relabeled_state_v1\transitions.npz", None),
    ("IQL v1 (smooth)",      r"D:\soarm101\rl_iql\runs\iql_state_v1_500k\iql_final.pt",
                              r"D:\soarm101\rl_iql\relabeled_state_v1\transitions.npz", None),
    ("IQL v3 (gripper)",     r"D:\soarm101\rl_iql\runs\iql_state_v3_500k\iql_final.pt",
                              r"D:\soarm101\rl_iql\relabeled_state_v3\transitions.npz", None),
    ("Vision-IQL v3",        r"D:\soarm101\rl_iql\runs\iql_vision_v3_500k\iql_final.pt",
                              r"D:\soarm101\rl_iql\relabeled_state_v3\transitions_vision.npz", None),
]
# Add regularized vision-IQL if it exists
import os
reg_path = r"D:\soarm101\rl_iql\runs\iql_vision_v3_regularized\iql_final.pt"
if os.path.exists(reg_path):
    CKPTS.append(("Vision-IQL v3 reg",
                  reg_path,
                  r"D:\soarm101\rl_iql\relabeled_state_v3\transitions_vision.npz", None))


HOLDOUT_SEED = 42
N_HOLDOUT_EPS = 10
CHUNK_WINDOW = 8


def load_actor_from_ckpt(ckpt_path: str, state_dim: int, action_dim: int,
                          device: str) -> tuple[GaussianActor, dict]:
    """Reconstruct GaussianActor from either BC or IQL checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt.get("args", {})
    hidden_dim = args.get("hidden_dim", 256)
    n_hidden = args.get("n_hidden", 2)
    dropout = args.get("dropout", 0.0)
    actor = GaussianActor(state_dim, action_dim, hidden_dim=hidden_dim,
                           n_hidden=n_hidden, dropout=dropout).to(device)
    if "agent" in ckpt:
        actor.load_state_dict(ckpt["agent"]["actor"])
    elif "actor" in ckpt:
        actor.load_state_dict(ckpt["actor"])
    else:
        raise KeyError(f"No actor in {ckpt_path}, keys: {ckpt.keys()}")
    actor.eval()
    return actor, ckpt


def load_normalizer(ckpt: dict, device: str) -> Normalizer:
    n = ckpt["normalizer"]
    return Normalizer(n["state_mean"], n["state_std"], n["action_min"], n["action_max"],
                      device=device)


@torch.no_grad()
def evaluate(actor: GaussianActor, normalizer: Normalizer,
             holdout_state: torch.Tensor, holdout_action: torch.Tensor,
             holdout_ep_id: np.ndarray, holdout_frame_idx: np.ndarray,
             device: str) -> dict:
    """Compute NLL, MSE, jitter, chunk_mse on holdout."""
    s_norm = normalizer.norm_state(holdout_state)
    a_norm = normalizer.norm_action(holdout_action)

    # --- NLL ---
    log_prob = actor.log_prob(s_norm, a_norm)  # (N,)
    nll_per_sample = -log_prob
    nll_mean = nll_per_sample.mean().item()
    nll_median = nll_per_sample.median().item()

    # --- MSE / MAE / σ ---
    mean_norm, log_std = actor(s_norm)
    a_pred_norm = torch.tanh(mean_norm)
    mse_norm = (a_pred_norm - a_norm).pow(2).mean().item()
    a_pred_raw = normalizer.denorm_action(a_pred_norm)
    mae_raw = (a_pred_raw - holdout_action).abs().mean().item()
    sigma_mean = log_std.exp().mean().item()

    # --- Jitter: ||a_pred(t+1) - a_pred(t)||² over consecutive frames in SAME episode ---
    pred_jitter_buf, demo_jitter_buf = [], []
    for ep in np.unique(holdout_ep_id):
        mask = holdout_ep_id == ep
        if mask.sum() < 2:
            continue
        # Sort by frame_idx within episode
        idx = np.where(mask)[0]
        order = np.argsort(holdout_frame_idx[idx])
        sorted_idx = idx[order]
        a_pred_ep = a_pred_norm[sorted_idx].cpu().numpy()
        a_demo_ep = a_norm[sorted_idx].cpu().numpy()
        pred_jitter_buf.append(np.sum((a_pred_ep[1:] - a_pred_ep[:-1])**2, axis=1).mean())
        demo_jitter_buf.append(np.sum((a_demo_ep[1:] - a_demo_ep[:-1])**2, axis=1).mean())
    pred_jitter = float(np.mean(pred_jitter_buf))
    demo_jitter = float(np.mean(demo_jitter_buf))
    jitter_ratio = pred_jitter / demo_jitter if demo_jitter > 0 else float("nan")

    # --- Chunk MSE: average per-step MSE in sliding window of CHUNK_WINDOW frames ---
    # (real states, real demo actions — equivalent to averaging single-step MSE
    #  over temporal neighborhoods; gives sense of how MSE varies along trajectories)
    chunk_mses = []
    for ep in np.unique(holdout_ep_id):
        mask = holdout_ep_id == ep
        idx = np.where(mask)[0]
        order = np.argsort(holdout_frame_idx[idx])
        sorted_idx = idx[order]
        if len(sorted_idx) < CHUNK_WINDOW:
            continue
        a_pred_ep = a_pred_norm[sorted_idx].cpu().numpy()
        a_demo_ep = a_norm[sorted_idx].cpu().numpy()
        # Per-frame MSE
        per_frame_mse = ((a_pred_ep - a_demo_ep)**2).mean(-1)  # (T_ep,)
        # Sliding average
        for start in range(0, len(per_frame_mse) - CHUNK_WINDOW + 1):
            chunk_mses.append(per_frame_mse[start:start+CHUNK_WINDOW].mean())
    chunk_mse_8 = float(np.mean(chunk_mses))

    return {
        "nll_mean": nll_mean,
        "nll_median": nll_median,
        "mse_norm": mse_norm,
        "mae_raw": mae_raw,
        "sigma_mean": sigma_mean,
        "pred_jitter": pred_jitter,
        "demo_jitter": demo_jitter,
        "jitter_ratio": jitter_ratio,
        "chunk_mse_8": chunk_mse_8,
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    results = []
    for name, ckpt_path, trans_path, _ in CKPTS:
        print(f"=== {name} ===")
        print(f"  ckpt: {ckpt_path}")
        print(f"  transitions: {trans_path}")

        # Load transitions
        d = np.load(trans_path)
        state = d["state"].astype(np.float32)
        action = d["action"].astype(np.float32)
        episode_id = d["episode_id"]
        frame_idx = d["frame_idx"]
        state_dim = state.shape[1]
        action_dim = action.shape[1]
        print(f"  state_dim={state_dim}  action_dim={action_dim}  N={len(state)}")

        # Reproduce holdout split (same seed as training)
        rng = np.random.default_rng(HOLDOUT_SEED)
        unique_eps = np.unique(episode_id)
        rng.shuffle(unique_eps)
        holdout_eps_set = set(unique_eps[:N_HOLDOUT_EPS].tolist())
        is_holdout = np.array([e in holdout_eps_set for e in episode_id])
        holdout_idx = np.where(is_holdout)[0]
        print(f"  holdout N={len(holdout_idx)}")

        # Load actor
        try:
            actor, ckpt = load_actor_from_ckpt(ckpt_path, state_dim, action_dim, device)
        except Exception as e:
            print(f"  ERROR loading: {e}")
            continue
        normalizer = load_normalizer(ckpt, device)

        # Evaluate
        ho_state = torch.as_tensor(state[holdout_idx], device=device)
        ho_action = torch.as_tensor(action[holdout_idx], device=device)
        metrics = evaluate(actor, normalizer, ho_state, ho_action,
                           episode_id[holdout_idx], frame_idx[holdout_idx], device)
        metrics["name"] = name
        results.append(metrics)
        for k, v in metrics.items():
            if k != "name":
                print(f"    {k:<14s} {v:.5f}")
        print()

    # === Summary table ===
    print("=" * 110)
    print(f"{'Variant':<22} {'NLL_mean':>10} {'NLL_med':>10} {'MSE_norm':>10} {'σ_mean':>9} "
          f"{'pred_jit':>10} {'demo_jit':>10} {'jit_ratio':>10} {'chunk_MSE':>10}")
    print("-" * 110)
    for r in results:
        print(f"{r['name']:<22} {r['nll_mean']:>10.3f} {r['nll_median']:>10.3f} "
              f"{r['mse_norm']:>10.5f} {r['sigma_mean']:>9.4f} "
              f"{r['pred_jitter']:>10.5f} {r['demo_jitter']:>10.5f} "
              f"{r['jitter_ratio']:>10.3f} {r['chunk_mse_8']:>10.5f}")

    # Save to npz for plotting later
    if results:
        import json
        out_path = Path(r"D:\soarm101\rl_iql\plots\nll_eval_results.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved results: {out_path}")


if __name__ == "__main__":
    main()
