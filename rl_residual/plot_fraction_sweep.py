"""Plot fraction sweep: 0.1, 0.2, 0.3, 0.5 of Residual IQL."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch

def load_h(p):
    return torch.load(p, map_location="cpu", weights_only=False)["history"]

CKPTS = [
    ("fraction=0.1", r"D:\soarm101\rl_residual\runs\residual_iql_f01\residual_iql_final.pt", "#e41a1c"),
    ("fraction=0.2", r"D:\soarm101\rl_residual\runs\residual_iql_v1\residual_iql_final.pt", "#377eb8"),
    ("fraction=0.3", r"D:\soarm101\rl_residual\runs\residual_iql_f03\residual_iql_final.pt", "#4daf4a"),
    ("fraction=0.5", r"D:\soarm101\rl_residual\runs\residual_iql_f05\residual_iql_final.pt", "#984ea3"),
]

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

results = []
for name, path, color in CKPTS:
    h = load_h(path)
    step = np.array(h["eval_step"])
    mse = np.array(h["eval_mse_norm"])
    mae = np.array(h["eval_mae_raw"])
    mse_base = np.array(h["eval_mse_base"])
    mae_base = np.array(h["eval_mae_base"])
    best_i = int(np.argmin(mse))
    results.append((name, mse[best_i], mae[best_i], step[best_i], color))

    # Top row
    axes[0, 0].plot(step, mse, color=color, lw=1.8, label=f"{name} (best={mse[best_i]:.5f})")
    axes[0, 0].scatter([step[best_i]], [mse[best_i]], s=140, color=color, marker="*",
                       zorder=10, edgecolor="black", lw=1.2)
    axes[0, 1].plot(step, mae, color=color, lw=1.8, label=name)
    train_step = np.array(h["step"])
    axes[0, 2].plot(train_step, h["weights_mean"], color=color, lw=1.4, label=name)

    # Bottom row: residual magnitude, Q growth, actor loss
    axes[1, 0].plot(h["step"], h["residual_pred_mag"], color=color, lw=1.8, ls="-",
                    label=f"{name} pred")
    axes[1, 0].plot(h["step"], h["residual_target_mag"], color=color, lw=1.0, ls="--",
                    alpha=0.5, label=f"{name} target" if name == "fraction=0.5" else None)
    axes[1, 1].plot(h["step"], h["q_mean"], color=color, lw=1.8, label=name)
    axes[1, 2].plot(h["step"], h["actor_loss"], color=color, lw=1.8, label=name)

# SmolVLA baseline horizontal
base_mse = np.mean(load_h(CKPTS[0][1])["eval_mse_base"])
base_mae = np.mean(load_h(CKPTS[0][1])["eval_mae_base"])
axes[0, 0].axhline(base_mse, color="#888", ls="--", lw=1.2, label=f"SmolVLA alone={base_mse:.5f}")
axes[0, 1].axhline(base_mae, color="#888", ls="--", lw=1.2, label=f"SmolVLA alone={base_mae:.3f}°")

axes[0, 0].set_xlabel("step"); axes[0, 0].set_ylabel("Hold-out MSE_norm")
axes[0, 0].set_title("Hold-out total action MSE"); axes[0, 0].legend(fontsize=8); axes[0, 0].grid(alpha=0.3)

axes[0, 1].set_xlabel("step"); axes[0, 1].set_ylabel("Hold-out MAE (degrees)")
axes[0, 1].set_title("Hold-out total action MAE"); axes[0, 1].legend(fontsize=8); axes[0, 1].grid(alpha=0.3)

axes[0, 2].set_xlabel("step"); axes[0, 2].set_ylabel("AWR weight mean")
axes[0, 2].set_title("AWR weight (1.0 = uniform = BC)"); axes[0, 2].legend(fontsize=8); axes[0, 2].grid(alpha=0.3)
axes[0, 2].axhline(1.0, color="gray", ls=":", lw=0.7)

axes[1, 0].set_xlabel("step"); axes[1, 0].set_ylabel("|residual| mean")
axes[1, 0].set_title("Residual magnitude — solid=actor pred, dashed=demo target"); axes[1, 0].legend(fontsize=7); axes[1, 0].grid(alpha=0.3)

axes[1, 1].set_xlabel("step"); axes[1, 1].set_ylabel("Q_mean")
axes[1, 1].set_title("Q running mean"); axes[1, 1].legend(fontsize=8); axes[1, 1].grid(alpha=0.3)

axes[1, 2].set_xlabel("step"); axes[1, 2].set_ylabel("Actor loss")
axes[1, 2].set_title("Actor loss"); axes[1, 2].legend(fontsize=8); axes[1, 2].grid(alpha=0.3)

fig.suptitle("Residual IQL — residual_fraction sweep (0.1 / 0.2 / 0.3 / 0.5)",
             fontsize=14, fontweight="bold")
fig.tight_layout()
out = Path(r"D:\soarm101\rl_iql\plots\residual_fraction_sweep.png")
fig.savefig(out, dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"saved {out}\n")

# Summary table
print(f"{'Config':<14} {'Best MSE':>11} {'Best MAE':>11} {'@ step':>9}")
print("-" * 50)
for name, mse, mae, step, _ in results:
    print(f"{name:<14} {mse:>11.5f} {mae:>11.3f}° {step:>9}")
print(f"{'SmolVLA alone':<14} {base_mse:>11.5f} {base_mae:>11.3f}° {'(baseline)':>9}")
