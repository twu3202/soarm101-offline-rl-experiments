"""Two diagnostic plots:
1. Success-frame distribution across 101 episodes (histogram + per-episode dot)
2. IQL training progress (loss curves + eval action MSE)

Outputs:
    D:\\soarm101\\rl_iql\\plots\\success_frame_distribution.png
    D:\\soarm101\\rl_iql\\plots\\iql_training_progress.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_success_distribution(
    meta_path: Path = Path(r"D:\soarm101\rl_iql\relabeled_state_v1\episodes_meta.npz"),
    fps: int = 30,
    out_path: Path = Path(r"D:\soarm101\rl_iql\plots\success_frame_distribution.png"),
):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = np.load(meta_path)
    success_frames = meta["success_frame"]
    raw_length = meta["raw_length"]
    truncated_length = meta["truncated_length"]
    episode_ids = meta["episode_id"]
    success_secs = success_frames / fps
    idle_tail_secs = (raw_length - success_frames) / fps

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # --- Top left: histogram of success-frame seconds ---
    ax = axes[0, 0]
    bins = np.arange(7.0, 13.5, 0.25)
    ax.hist(success_secs, bins=bins, color="#4a90e2", edgecolor="white", alpha=0.85)
    ax.axvline(7.0, color="r", ls="--", lw=1, label="window [7s, 13.4s]")
    ax.axvline(13.4, color="r", ls="--", lw=1)
    ax.axvline(success_secs.mean(), color="darkorange", ls="-", lw=2,
               label=f"mean={success_secs.mean():.2f}s")
    ax.axvline(np.median(success_secs), color="green", ls="-", lw=2,
               label=f"median={np.median(success_secs):.2f}s")
    ax.set_xlabel("Success frame (seconds)")
    ax.set_ylabel("Episode count")
    ax.set_title(f"Distribution of detected success frames (N={len(success_secs)})")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    # --- Top right: scatter per-episode ---
    ax = axes[0, 1]
    ax.scatter(episode_ids, success_secs, c=success_secs, cmap="viridis",
               s=18, alpha=0.85, edgecolor="black", linewidth=0.3)
    ax.axhline(7.0, color="r", ls="--", lw=1, alpha=0.6)
    ax.axhline(13.4, color="r", ls="--", lw=1, alpha=0.6)
    ax.set_xlabel("Episode id")
    ax.set_ylabel("Success frame (s)")
    ax.set_title("Per-episode success time")
    ax.grid(alpha=0.3)

    # --- Bottom left: idle tail histogram ---
    ax = axes[1, 0]
    ax.hist(idle_tail_secs, bins=np.arange(0, 6.5, 0.25),
            color="#e74c3c", edgecolor="white", alpha=0.85)
    ax.axvline(idle_tail_secs.mean(), color="darkblue", ls="-", lw=2,
               label=f"mean={idle_tail_secs.mean():.2f}s")
    ax.set_xlabel("Idle tail (s) — recorded but task done")
    ax.set_ylabel("Episode count")
    ax.set_title("Length of idle tail removed by truncation")
    ax.legend()
    ax.grid(alpha=0.3)

    # --- Bottom right: raw vs truncated length ---
    ax = axes[1, 1]
    ax.bar(np.arange(len(episode_ids)), raw_length / fps,
           color="lightgray", label="raw (recorded)")
    ax.bar(np.arange(len(episode_ids)), truncated_length / fps,
           color="#4a90e2", label="kept after truncation")
    ax.set_xlabel("Episode index (sorted by id)")
    ax.set_ylabel("Duration (s)")
    ax.set_title("Recorded length vs kept length per episode")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3, axis="y")

    fig.suptitle("State-based success detection — distribution analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")
    print(f"  mean success: {success_secs.mean():.2f}s  median: {np.median(success_secs):.2f}s")
    print(f"  mean idle tail: {idle_tail_secs.mean():.2f}s "
          f"({(idle_tail_secs*fps).mean():.0f} frames)")


def find_latest_ckpt(run_dir: Path) -> Path | None:
    ckpts = sorted(run_dir.glob("iql_step*.pt"))
    if not ckpts:
        # Try iql_final.pt
        final = run_dir / "iql_final.pt"
        return final if final.exists() else None
    return ckpts[-1]


def plot_training_progress(
    run_dir: Path = Path(r"D:\soarm101\rl_iql\runs\iql_state_v1_500k"),
    out_path: Path = Path(r"D:\soarm101\rl_iql\plots\iql_training_progress.png"),
):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = find_latest_ckpt(run_dir)
    if ckpt_path is None:
        print(f"No checkpoint found in {run_dir}")
        return
    print(f"Loading {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    h = ckpt["history"]
    step = np.array(h["step"])
    current_step = int(ckpt["step"])

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    # --- Value loss ---
    ax = axes[0, 0]
    ax.plot(step, h["value_loss"], color="#2c7fb8")
    ax.set_xlabel("step")
    ax.set_ylabel("Value loss (expectile)")
    ax.set_title("V(s) loss")
    ax.set_yscale("symlog", linthresh=1e-4)
    ax.grid(alpha=0.3)

    # --- Critic loss ---
    ax = axes[0, 1]
    ax.plot(step, h["critic_loss"], color="#d95f0e")
    ax.set_xlabel("step")
    ax.set_ylabel("Critic loss (TD MSE)")
    ax.set_title("Q(s,a) loss")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)

    # --- Actor loss ---
    ax = axes[0, 2]
    ax.plot(step, h["actor_loss"], color="#1a9850")
    ax.set_xlabel("step")
    ax.set_ylabel("Actor loss (AWR, −E[w·log π])")
    ax.set_title("π(a|s) loss — more negative = sharper policy")
    ax.grid(alpha=0.3)

    # --- Q vs V ---
    ax = axes[1, 0]
    ax.plot(step, h["q_mean"], label="Q_mean", color="#d95f0e")
    ax.plot(step, h["v_mean"], label="V_mean", color="#2c7fb8")
    ax.set_xlabel("step")
    ax.set_ylabel("Value estimate")
    ax.set_title("Q vs V running average")
    ax.legend()
    ax.grid(alpha=0.3)

    # --- AWR weight stats ---
    ax = axes[1, 1]
    ax.plot(step, h["weights_mean"], color="#7b3294", label="weights_mean")
    ax.set_xlabel("step")
    ax.set_ylabel("AWR weight  exp(β·A)")
    ax.set_title("Actor AWR weight (mean)")
    ax.axhline(1.0, color="gray", ls="--", lw=0.7, label="uniform (=BC)")
    ax.legend()
    ax.grid(alpha=0.3)

    # --- Eval action MSE/MAE ---
    ax = axes[1, 2]
    if h["eval_step"]:
        eval_step = np.array(h["eval_step"])
        ax.plot(eval_step, h["eval_mse_norm"], "o-", color="#3690c0", label="MSE (norm action)")
        ax.set_xlabel("step")
        ax.set_ylabel("Action MSE (normalized [-1,1])", color="#3690c0")
        ax.tick_params(axis="y", labelcolor="#3690c0")
        ax.grid(alpha=0.3)
        # Second y axis for MAE in raw joint degrees
        ax2 = ax.twinx()
        ax2.plot(eval_step, h["eval_mae_raw"], "s--", color="#e34a33", label="MAE (raw degrees)")
        ax2.set_ylabel("Action MAE (raw joint units)", color="#e34a33")
        ax2.tick_params(axis="y", labelcolor="#e34a33")
        ax.set_title("Hold-out action prediction error")
    else:
        ax.text(0.5, 0.5, "no eval data yet", ha="center", va="center")

    args = ckpt.get("args", {})
    title = (f"IQL training @ step {current_step:,}  "
             f"(τ={args.get('expectile')}, β={args.get('temperature')}, γ={args.get('discount')})")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")
    if h["eval_step"]:
        print(f"  latest eval @ step {h['eval_step'][-1]}: "
              f"MSE_norm={h['eval_mse_norm'][-1]:.4f}  "
              f"MAE_raw={h['eval_mae_raw'][-1]:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=r"D:\soarm101\rl_iql\runs\iql_state_v1_500k")
    ap.add_argument("--out_dir", default=r"D:\soarm101\rl_iql\plots")
    ap.add_argument("--skip_dist", action="store_true")
    ap.add_argument("--skip_train", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not args.skip_dist:
        plot_success_distribution(out_path=out_dir / "success_frame_distribution.png")
    if not args.skip_train:
        plot_training_progress(run_dir=Path(args.run_dir),
                               out_path=out_dir / "iql_training_progress.png")


if __name__ == "__main__":
    main()
