"""5-way comparison: BC v1, IQL v1, IQL v3, Vision-IQL v3, Residual IQL v1.
Also includes the SmolVLA-base reference line.
"""
from pathlib import Path

import json
import matplotlib.pyplot as plt
import numpy as np
import torch


def load_h(p):
    return torch.load(p, map_location="cpu", weights_only=False)["history"]


configs = [
    ("BC v1",              r"D:\soarm101\rl_iql\runs\bc_state_v1\bc_final.pt",            "#d95f0e", "s"),
    ("IQL v1 (smooth)",     r"D:\soarm101\rl_iql\runs\iql_state_v1_500k\iql_final.pt",    "#2c7fb8", "o"),
    ("IQL v3 (gripper)",    r"D:\soarm101\rl_iql\runs\iql_state_v3_500k\iql_final.pt",    "#7b3294", "^"),
    ("Vision-IQL v3",       r"D:\soarm101\rl_iql\runs\iql_vision_v3_500k\iql_final.pt",   "#1a9850", "D"),
]

# Residual IQL — may still be running, use latest ckpt
residual_path = Path(r"D:\soarm101\rl_residual\runs\residual_iql_v1")
res_ckpts = sorted(residual_path.glob("residual_iql_step*.pt"))
if (residual_path / "residual_iql_final.pt").exists():
    residual_ckpt = residual_path / "residual_iql_final.pt"
else:
    residual_ckpt = res_ckpts[-1] if res_ckpts else None

print(f"Using Residual ckpt: {residual_ckpt}")

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

summary = []

for name, path, color, marker in configs:
    h = load_h(path)
    step = h["eval_step"]
    mse = h["eval_mse_norm"]
    mae = h["eval_mae_raw"]
    best_i = int(np.argmin(mse))
    summary.append((name, mse[best_i], step[best_i], mse[-1], color))
    axes[0].plot(step, mse, marker=marker, color=color, label=f"{name} (best={mse[best_i]:.5f})",
                  lw=1.4, markersize=4, alpha=0.85)
    axes[0].scatter([step[best_i]], [mse[best_i]], s=180, color=color, marker="*",
                     zorder=10, edgecolor="black", linewidth=1.3)
    axes[1].plot(step, mae, marker=marker, color=color, label=name,
                  lw=1.4, markersize=4, alpha=0.85)

# Residual IQL
if residual_ckpt:
    h = load_h(residual_ckpt)
    step = h["eval_step"]
    mse = h["eval_mse_norm"]
    mae = h["eval_mae_raw"]
    mse_base = h["eval_mse_base"]
    mae_base = h["eval_mae_base"]
    best_i = int(np.argmin(mse))
    summary.append(("Residual IQL v1", mse[best_i], step[best_i], mse[-1], "#e41a1c"))

    axes[0].plot(step, mse, marker="P", color="#e41a1c",
                  label=f"Residual IQL v1 (best={mse[best_i]:.5f})",
                  lw=2.2, markersize=5, alpha=0.95)
    axes[0].scatter([step[best_i]], [mse[best_i]], s=220, color="#e41a1c", marker="*",
                     zorder=11, edgecolor="black", linewidth=1.5)
    # SmolVLA baseline horizontal line
    axes[0].axhline(np.mean(mse_base), color="#444", ls="--", lw=1.2,
                     label=f"SmolVLA alone ({np.mean(mse_base):.5f})", zorder=3)

    axes[1].plot(step, mae, marker="P", color="#e41a1c",
                  label="Residual IQL v1", lw=2.2, markersize=5)
    axes[1].axhline(np.mean(mae_base), color="#444", ls="--", lw=1.2,
                     label=f"SmolVLA alone ({np.mean(mae_base):.3f}°)")

axes[0].set_xlabel("Training step")
axes[0].set_ylabel("Hold-out action MSE (normalized [-1, 1])")
axes[0].set_title("Hold-out action prediction MSE — 5-way + SmolVLA baseline")
axes[0].legend(loc="upper right", fontsize=10)
axes[0].grid(alpha=0.3)

axes[1].set_xlabel("Training step")
axes[1].set_ylabel("Hold-out action MAE (raw joint degrees)")
axes[1].set_title("Same comparison in raw-action space")
axes[1].legend(loc="upper right", fontsize=10)
axes[1].grid(alpha=0.3)

fig.suptitle("Offline RL variants on SO-ARM101 napkin handoff (vs SmolVLA v2 baseline)",
             fontsize=13, fontweight="bold")
fig.tight_layout()
out_path = Path(r"D:\soarm101\rl_iql\plots\comparison_5way.png")
fig.savefig(out_path, dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"saved {out_path}\n")

# Table
print(f"{'Variant':<24} {'Best MSE':>12} {'@ step':>10} {'Last MSE':>12}")
print("-" * 65)
for name, best, step, last, _ in summary:
    print(f"{name:<24} {best:>12.5f} {step:>10} {last:>12.5f}")

# Improvement over SmolVLA-base
if residual_ckpt:
    base_mse = np.mean(h["eval_mse_base"])
    print(f"\nSmolVLA-base reference: {base_mse:.5f}")
    print(f"Improvement vs SmolVLA-base:")
    for name, best, _, _, _ in summary:
        rel = (base_mse - best) / base_mse * 100
        print(f"  {name:<24}: {rel:+6.1f}%")
