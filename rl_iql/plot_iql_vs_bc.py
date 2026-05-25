"""Overlay IQL vs BC eval MSE/MAE — apples-to-apples comparison."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch

def load_h(ckpt_path):
    return torch.load(ckpt_path, map_location="cpu", weights_only=False)["history"]

iql = load_h(r"D:\soarm101\rl_iql\runs\iql_state_v1_500k\iql_final.pt")
bc = load_h(r"D:\soarm101\rl_iql\runs\bc_state_v1\bc_final.pt")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# --- MSE (normalized) ---
ax = axes[0]
ax.plot(iql["eval_step"], iql["eval_mse_norm"], "o-", color="#2c7fb8", label="IQL (state v1)", lw=2)
ax.plot(bc["eval_step"], bc["eval_mse_norm"], "s-", color="#d95f0e", label="BC (state v1)", lw=2)
# Best markers
best_iql = min(range(len(iql["eval_mse_norm"])), key=lambda i: iql["eval_mse_norm"][i])
best_bc = min(range(len(bc["eval_mse_norm"])), key=lambda i: bc["eval_mse_norm"][i])
ax.scatter([iql["eval_step"][best_iql]], [iql["eval_mse_norm"][best_iql]],
           s=200, color="#2c7fb8", marker="*", zorder=5, edgecolor="black",
           label=f"IQL best @ step {iql['eval_step'][best_iql]}: {iql['eval_mse_norm'][best_iql]:.5f}")
ax.scatter([bc["eval_step"][best_bc]], [bc["eval_mse_norm"][best_bc]],
           s=200, color="#d95f0e", marker="*", zorder=5, edgecolor="black",
           label=f"BC best @ step {bc['eval_step'][best_bc]}: {bc['eval_mse_norm'][best_bc]:.5f}")
ax.set_xlabel("Training step")
ax.set_ylabel("Hold-out action MSE (normalized [-1,1])")
ax.set_title("IQL vs BC — action prediction MSE on hold-out 10 episodes")
ax.legend(loc="lower right", fontsize=10)
ax.grid(alpha=0.3)

# --- MAE (raw degrees) ---
ax = axes[1]
ax.plot(iql["eval_step"], iql["eval_mae_raw"], "o-", color="#2c7fb8", label="IQL", lw=2)
ax.plot(bc["eval_step"], bc["eval_mae_raw"], "s-", color="#d95f0e", label="BC", lw=2)
ax.set_xlabel("Training step")
ax.set_ylabel("Hold-out action MAE (raw joint degrees)")
ax.set_title("Same comparison in raw-action space")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)

fig.suptitle("IQL vs BC baseline (state-only, 6D qpos, same holdout, same seed)",
             fontsize=13, fontweight="bold")
fig.tight_layout()
out_path = Path(r"D:\soarm101\rl_iql\plots\iql_vs_bc.png")
fig.savefig(out_path, dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"saved {out_path}")
print()
print(f"IQL best MSE: {iql['eval_mse_norm'][best_iql]:.5f} @ step {iql['eval_step'][best_iql]}")
print(f"BC  best MSE: {bc['eval_mse_norm'][best_bc]:.5f} @ step {bc['eval_step'][best_bc]}")
delta = (bc['eval_mse_norm'][best_bc] - iql['eval_mse_norm'][best_iql]) / bc['eval_mse_norm'][best_bc] * 100
print(f"IQL improvement over BC: {delta:+.1f}% (negative = BC won)")
