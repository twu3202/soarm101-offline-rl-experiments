"""Visualize v3 phase assignments — gripper trajectory + 4 event markers + colored phase bands."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

fps = 30
sample_eps = [0, 14, 28, 42, 56, 70, 84, 100]

fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharey=True)
axes = axes.flatten()

PHASE_COLORS = {
    "idle":    "#cccccc",
    "descend": "#ffe5b4",
    "carry":   "#b4e8b4",
    "release": "#b4d4ff",
    "done":    "#ff9999",
}

for ax_i, ep_idx in enumerate(sample_eps):
    sd = np.load(f"D:/soarm101/rl_iql/relabeled_state_v3/scores_per_episode/episode_{ep_idx:06d}.npz")
    g = sd["gripper"]
    o1 = int(sd["open1"])
    c1 = int(sd["close1"])
    o2 = int(sd["open2"])
    suc = int(sd["success_frame"])
    progress = sd["progress"]
    method = sd["close1_method"]
    T = len(g)
    t = np.arange(T) / fps

    ax = axes[ax_i]
    # Phase color bands (background)
    ax.axvspan(0, o1/fps,            color=PHASE_COLORS["idle"], alpha=0.5)
    ax.axvspan(o1/fps, c1/fps,       color=PHASE_COLORS["descend"], alpha=0.5)
    ax.axvspan(c1/fps, o2/fps,       color=PHASE_COLORS["carry"], alpha=0.5)
    ax.axvspan(o2/fps, suc/fps,      color=PHASE_COLORS["release"], alpha=0.5)
    ax.axvspan(suc/fps, T/fps,       color=PHASE_COLORS["done"], alpha=0.5)

    # Gripper trajectory
    ax.plot(t, g, color="black", lw=1.2, label="gripper.pos")

    # Event markers
    ax.axvline(o1/fps, color="darkgreen", ls="--", lw=1.5)
    ax.scatter([o1/fps], [g[o1]], color="darkgreen", s=80, zorder=5, marker="^", edgecolor="black", label=f"Open#1 ({o1/fps:.1f}s)")
    ax.axvline(c1/fps, color="darkorange", ls="--", lw=1.5)
    ax.scatter([c1/fps], [g[c1]], color="darkorange", s=120, zorder=5, marker="v", edgecolor="black", label=f"Close#1 ({c1/fps:.1f}s) {'[fb]' if method == 'fallback_midpoint' else ''}")
    ax.axvline(o2/fps, color="darkred", ls="--", lw=1.5)
    ax.scatter([o2/fps], [g[o2]], color="darkred", s=80, zorder=5, marker="^", edgecolor="black", label=f"Open#2 ({o2/fps:.1f}s)")
    ax.axvline(suc/fps, color="black", ls=":", lw=1.2, label=f"Success ({suc/fps:.1f}s)")

    # Progress overlay (right y axis)
    ax2 = ax.twinx()
    ax2.plot(t, progress, color="blue", lw=2, alpha=0.7, label="progress")
    ax2.set_ylim(-0.05, 1.1)
    ax2.set_yticks([0, 0.2, 0.5, 0.8, 1.0])
    if ax_i % 4 == 3:
        ax2.set_ylabel("progress (phase value)", color="blue")
    ax2.tick_params(axis="y", labelcolor="blue")

    ax.set_title(f"Episode {ep_idx}")
    ax.set_xlabel("Time (s)")
    if ax_i % 4 == 0:
        ax.set_ylabel("gripper.pos")
    ax.legend(fontsize=6, loc="upper left")
    ax.set_ylim(-5, 75)

fig.suptitle("V3 phase assignments: 4 events + 5 colored phases (gray=idle, yellow=descend, green=carry, blue=release, red=done)",
             fontsize=12, fontweight="bold")
fig.tight_layout()
out = Path("D:/soarm101/rl_iql/plots/v3_phases.png")
fig.savefig(out, dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"saved {out}")
