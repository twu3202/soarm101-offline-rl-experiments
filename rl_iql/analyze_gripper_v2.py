"""V2 — proper peak detection to find the TWO gripper open events per episode."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from scipy.signal import find_peaks

ROOT = Path(r"D:\hf_cache\lerobot\Twu31\so101_hand_blue_napkin")
fps = json.loads((ROOT / "meta" / "info.json").read_text())["fps"]

# Tunable: a "peak" is a local maximum at least PEAK_PROMINENCE units above neighbors
PEAK_PROMINENCE = 8.0   # gripper.pos must rise by 8+ from base
PEAK_MIN_HEIGHT = 15.0  # peak value must exceed 15 (above noise floor)
PEAK_MIN_DIST_S = 2.0   # peaks must be at least 2s apart

sample_eps = [0, 14, 28, 42, 56, 70, 84, 100]
fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharey=True)
axes = axes.flatten()

# Stats across all
peak1_times, peak2_times = [], []
n_peaks_per_ep = []

for ep_idx in range(101):
    df = pq.read_table(str(ROOT / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet")).to_pandas()
    g = np.stack(df["observation.state"].values).astype(np.float32)[:, 5]
    # Smooth (avoid spurious peaks)
    win = 10
    smoothed = np.convolve(g, np.ones(win)/win, mode="same")
    # find_peaks with prominence
    peaks, props = find_peaks(smoothed,
                               prominence=PEAK_PROMINENCE,
                               height=PEAK_MIN_HEIGHT,
                               distance=int(PEAK_MIN_DIST_S * fps))
    n_peaks_per_ep.append(len(peaks))

    if len(peaks) >= 1:
        peak1_times.append(peaks[0] / fps)
    if len(peaks) >= 2:
        peak2_times.append(peaks[1] / fps)

    if ep_idx in sample_eps:
        ax = axes[sample_eps.index(ep_idx)]
        t = np.arange(len(g)) / fps
        ax.plot(t, g, color="#888", lw=0.8, alpha=0.5, label="raw")
        ax.plot(t, smoothed, color="#2c7fb8", lw=1.5, label="smoothed")
        # Mark peaks
        colors = ["green", "red", "purple", "orange"]
        for i, pk in enumerate(peaks):
            c = colors[i % 4]
            ax.axvline(pk/fps, color=c, ls="--", alpha=0.8, lw=1.2,
                       label=f"peak{i+1}@{pk/fps:.1f}s (h={smoothed[pk]:.0f})")
            ax.scatter([pk/fps], [smoothed[pk]], color=c, s=80, zorder=5, edgecolor="black")
        ax.set_title(f"Episode {ep_idx} ({len(peaks)} peaks)")
        ax.set_xlabel("Time (s)")
        if sample_eps.index(ep_idx) % 4 == 0:
            ax.set_ylabel("gripper.pos")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper right")

fig.suptitle(f"Gripper open-event detection (prominence≥{PEAK_PROMINENCE}, height≥{PEAK_MIN_HEIGHT})",
             fontsize=13, fontweight="bold")
fig.tight_layout()
out_path = Path(r"D:\soarm101\rl_iql\plots\gripper_peaks.png")
fig.savefig(out_path, dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"saved {out_path}")

# Stats
print(f"\n=== Across 101 episodes ===")
np_arr = np.array(n_peaks_per_ep)
for n in sorted(set(np_arr.tolist())):
    cnt = (np_arr == n).sum()
    print(f"  {n} peaks: {cnt} episodes ({cnt/101*100:.0f}%)")

print(f"\nFirst peak (GRASP open) time:")
p1 = np.array(peak1_times)
print(f"  N={len(p1)}  mean={p1.mean():.2f}s  median={np.median(p1):.2f}s  "
      f"min={p1.min():.1f}s  max={p1.max():.1f}s")

if peak2_times:
    print(f"\nSecond peak (RELEASE open) time:")
    p2 = np.array(peak2_times)
    print(f"  N={len(p2)}  mean={p2.mean():.2f}s  median={np.median(p2):.2f}s  "
          f"min={p2.min():.1f}s  max={p2.max():.1f}s")

    if len(p1) == len(p2):
        gap = p2 - p1
        print(f"\nGap between peaks: mean={gap.mean():.2f}s  median={np.median(gap):.2f}s")
