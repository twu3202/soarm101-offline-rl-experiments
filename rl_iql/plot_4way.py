"""4-way comparison: BC v1, IQL v1, IQL v3, Vision-IQL v3."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch

def load_h(ckpt):
    return torch.load(ckpt, map_location="cpu", weights_only=False)["history"]

configs = [
    ("BC v1",          r"D:\soarm101\rl_iql\runs\bc_state_v1\bc_final.pt",            "#d95f0e", "s"),
    ("IQL v1 (smooth)", r"D:\soarm101\rl_iql\runs\iql_state_v1_500k\iql_final.pt",    "#2c7fb8", "o"),
    ("IQL v3 (gripper)", r"D:\soarm101\rl_iql\runs\iql_state_v3_500k\iql_final.pt",   "#7b3294", "^"),
    ("Vision-IQL v3",   r"D:\soarm101\rl_iql\runs\iql_vision_v3_500k\iql_final.pt",   "#1a9850", "D"),
]

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

best_summary = []
for name, path, color, marker in configs:
    h = load_h(path)
    step = h["eval_step"]
    mse = h["eval_mse_norm"]
    mae = h["eval_mae_raw"]
    best_i = int(np.argmin(mse))
    best_summary.append((name, mse[best_i], step[best_i], mse[-1]))

    # Left: MSE
    axes[0].plot(step, mse, marker=marker, color=color, label=f"{name} (best={mse[best_i]:.5f})",
                  lw=1.5, markersize=5, alpha=0.85)
    axes[0].scatter([step[best_i]], [mse[best_i]], s=180, color=color, marker="*",
                     zorder=10, edgecolor="black", linewidth=1.5)
    # Right: MAE
    axes[1].plot(step, mae, marker=marker, color=color, label=name,
                  lw=1.5, markersize=5, alpha=0.85)

axes[0].set_xlabel("Training step")
axes[0].set_ylabel("Hold-out action MSE (normalized [-1,1])")
axes[0].set_title("Hold-out action prediction MSE — 4-way comparison")
axes[0].legend(loc="upper left", fontsize=10)
axes[0].grid(alpha=0.3)
axes[0].axhline(0.00680, color="gray", ls=":", lw=1, label="BC v1 best baseline")

axes[1].set_xlabel("Training step")
axes[1].set_ylabel("Hold-out action MAE (raw joint degrees)")
axes[1].set_title("Same comparison in raw-action space (degrees)")
axes[1].legend(loc="upper left")
axes[1].grid(alpha=0.3)

fig.suptitle("Offline RL variants on SO-ARM101 napkin handoff (101 demos, 10 holdout episodes)",
             fontsize=13, fontweight="bold")
fig.tight_layout()
out = Path(r"D:\soarm101\rl_iql\plots\comparison_4way.png")
fig.savefig(out, dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"saved {out}\n")

# Tabular summary
print(f"{'Variant':<22} {'Best MSE':>12} {'@ step':>10} {'Last MSE':>12} {'Δ best→last':>14}")
print("-" * 75)
for name, best_mse, best_step, last_mse in best_summary:
    delta = (last_mse - best_mse) / best_mse * 100
    print(f"{name:<22} {best_mse:>12.5f} {best_step:>10} {last_mse:>12.5f} {delta:>+13.1f}%")

# Relative ranking
print(f"\nRelative to BC v1 best ({best_summary[0][1]:.5f}):")
baseline = best_summary[0][1]
for name, best, _, _ in best_summary:
    rel = (best - baseline) / baseline * 100
    sym = "🟢" if rel <= 0 else "🔴"
    print(f"  {sym} {name:<22}: {rel:+.1f}%  ({best:.5f})")
