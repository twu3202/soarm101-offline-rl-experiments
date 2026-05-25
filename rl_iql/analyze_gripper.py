"""Visualize gripper trajectories across episodes — confirm 1 or 2 open/close events."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(r"D:\hf_cache\lerobot\Twu31\so101_hand_blue_napkin")
info = json.loads((ROOT / "meta" / "info.json").read_text())
fps = info["fps"]

# Sample 8 episodes spread across dataset
sample_eps = [0, 14, 28, 42, 56, 70, 84, 100]
fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharey=True)
axes = axes.flatten()

# Also build summary stats across ALL episodes
all_gripper = []
peak_times = []   # time of gripper max (open)
trough_times = [] # time of gripper min after peak (close)
all_transitions = []  # for each ep, count zero-crossings of gripper velocity

for ep_idx in range(101):
    df = pq.read_table(str(ROOT / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet")).to_pandas()
    state = np.stack(df["observation.state"].values).astype(np.float32)
    gripper = state[:, 5]
    all_gripper.append(gripper)
    t = np.arange(len(gripper)) / fps

    # Smooth
    win = 15
    smoothed = np.convolve(gripper, np.ones(win) / win, mode="same")
    # Velocity
    vel = np.diff(smoothed)
    # Zero crossings of velocity (where gripper changes direction)
    sign = np.sign(vel)
    crossings = np.where(np.diff(sign) != 0)[0]
    # Filter: only "significant" turning points (where local extremum is far from neighbors)
    significant = []
    for c in crossings:
        lo = max(0, c - 5)
        hi = min(len(smoothed), c + 5)
        local_range = smoothed[lo:hi].max() - smoothed[lo:hi].min()
        if local_range > 5.0:  # 5-unit change = meaningful
            significant.append(c)
    all_transitions.append(len(significant))

    # peak (max) time
    peak_idx = int(np.argmax(smoothed))
    peak_times.append(peak_idx / fps)
    # find min AFTER peak
    if peak_idx + 1 < len(smoothed):
        post_peak = smoothed[peak_idx:]
        trough_rel = int(np.argmin(post_peak))
        trough_times.append((peak_idx + trough_rel) / fps)

# Plot 8 sample episodes
for ax_i, ep_idx in enumerate(sample_eps):
    g = all_gripper[ep_idx]
    t = np.arange(len(g)) / fps
    axes[ax_i].plot(t, g, color="#2c7fb8", lw=1.5)
    # Mark peak
    peak_idx = int(np.argmax(g))
    axes[ax_i].axvline(peak_idx/fps, color="green", ls="--", alpha=0.7, lw=1, label=f"max@{peak_idx/fps:.1f}s")
    # Mark min after peak
    post = g[peak_idx:]
    trough_idx = peak_idx + int(np.argmin(post))
    axes[ax_i].axvline(trough_idx/fps, color="red", ls="--", alpha=0.7, lw=1, label=f"min@{trough_idx/fps:.1f}s")
    axes[ax_i].axhline(g[0], color="gray", ls=":", alpha=0.5, lw=0.8, label=f"init={g[0]:.0f}")
    axes[ax_i].set_title(f"Episode {ep_idx}")
    axes[ax_i].set_xlabel("Time (s)")
    if ax_i % 4 == 0:
        axes[ax_i].set_ylabel("gripper.pos")
    axes[ax_i].grid(alpha=0.3)
    axes[ax_i].legend(fontsize=8, loc="upper right")

fig.suptitle("Gripper trajectory — 8 sample episodes (find open/close events)", fontsize=13, fontweight="bold")
fig.tight_layout()
out_dir = Path(r"D:\soarm101\rl_iql\plots")
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "gripper_trajectories.png"
fig.savefig(out_path, dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"saved {out_path}")

# Summary across all 101 episodes
print(f"\n=== Across all 101 episodes ===")
trans_counts = np.array(all_transitions)
print(f"Significant turning points (open/close transitions) per ep:")
print(f"  mean={trans_counts.mean():.1f}  min={trans_counts.min()}  max={trans_counts.max()}")
for count in sorted(set(trans_counts.tolist())):
    n = (trans_counts == count).sum()
    print(f"    {count} transitions: {n} episodes ({n/101*100:.0f}%)")

print(f"\nGripper MAX (open peak) time across episodes:")
pt = np.array(peak_times)
print(f"  mean={pt.mean():.1f}s  median={np.median(pt):.1f}s  min={pt.min():.1f}s  max={pt.max():.1f}s")

print(f"\nGripper MIN-after-peak (close) time:")
tt = np.array(trough_times)
print(f"  mean={tt.mean():.1f}s  median={np.median(tt):.1f}s  min={tt.min():.1f}s  max={tt.max():.1f}s")
