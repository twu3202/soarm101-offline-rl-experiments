"""Quick sanity check for SigLIP prompts before running full vlm_relabel.py.

Picks N episodes, samples M frames spread evenly across each episode, scores them,
and writes a single visualization grid (per episode) showing image + score.

Use this to:
  1. Verify SigLIP scores correlate with task progress (low early, high after handoff)
  2. Tune prompts.py if early frames already score too high or success frames score too low
  3. Spot-check that the hard [10s, 20s] window is reasonable for your demos

Usage:
    cd D:\\soarm101\\rl_iql
    python validate_vlm.py \\
        --dataset_root D:\\hf_cache\\lerobot\\Twu31\\so101_hand_blue_napkin \\
        --episodes 0,25,50,75,100 --n_frames 12 \\
        --out_dir D:\\soarm101\\rl_iql\\validate_v1

Runs in ~1-2 min for 5 episodes × 12 frames.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModel, AutoProcessor

sys.path.insert(0, str(Path(__file__).parent))
from prompts import NEGATIVE_PROMPTS, POSITIVE_PROMPTS, score_to_reward

SIGLIP_MODEL_ID = "google/siglip-large-patch16-384"
CAMERA_KEY = "observation.images.front"


def decode_n_frames_uniform(video_path: Path, n: int) -> tuple[list[np.ndarray], list[int]]:
    """Decode all frames, then pick `n` evenly spaced ones. Returns (frames, frame_indices)."""
    container = av.open(str(video_path))
    all_frames = []
    for frame in container.decode(video=0):
        all_frames.append(frame.to_ndarray(format="rgb24"))
    container.close()
    T = len(all_frames)
    idxs = np.linspace(0, T - 1, n, dtype=int).tolist()
    return [all_frames[i] for i in idxs], idxs, T


def make_grid(frames: list[np.ndarray], scores: list[tuple[float, float, float]],
              frame_indices: list[int], fps: int, n_cols: int = 4) -> Image.Image:
    """Build a grid PIL image showing each frame + (pos, neg, progress) score overlay."""
    n = len(frames)
    n_rows = (n + n_cols - 1) // n_cols
    h, w = frames[0].shape[:2]
    H_per_row = h + 50  # 50px text bar
    grid = Image.new("RGB", (w * n_cols, H_per_row * n_rows), color=(20, 20, 20))
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    for i, (img, (pos, neg, prog), fi) in enumerate(zip(frames, scores, frame_indices)):
        r, c = divmod(i, n_cols)
        cell = Image.fromarray(img)
        grid.paste(cell, (c * w, r * H_per_row))
        # Score bar below
        bar = Image.new("RGB", (w, 50), color=(40, 40, 40))
        d = ImageDraw.Draw(bar)
        t_sec = fi / fps
        text = f"f={fi} ({t_sec:.1f}s) | pos={pos:.2f} neg={neg:.2f} prog={prog:.2f}"
        # Color: red→green by progress
        color = (int(255 * (1 - prog)), int(255 * prog), 50)
        d.text((6, 4), text, fill=color, font=font)
        # Progress bar
        bar_w = int(w * prog)
        d.rectangle([(0, 30), (bar_w, 45)], fill=color)
        grid.paste(bar, (c * w, r * H_per_row + h))
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", default=r"D:\hf_cache\lerobot\Twu31\so101_hand_blue_napkin")
    ap.add_argument("--out_dir", default=r"D:\soarm101\rl_iql\validate_v1")
    ap.add_argument("--episodes", default="0,25,50,75,100", help="Comma-sep ep indices")
    ap.add_argument("--n_frames", type=int, default=12, help="Frames per episode to sample")
    ap.add_argument("--siglip_model", default=SIGLIP_MODEL_ID)
    args = ap.parse_args()

    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    info = json.loads((dataset_root / "meta" / "info.json").read_text())
    fps = info["fps"]
    ep_indices = [int(x) for x in args.episodes.split(",")]
    print(f"Validating SigLIP on {len(ep_indices)} episodes × {args.n_frames} frames @ {fps}fps")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading SigLIP {args.siglip_model} on {device}...")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.siglip_model)
    model = AutoModel.from_pretrained(args.siglip_model, torch_dtype=torch.float16).to(device).eval()
    print(f"  loaded in {time.time()-t0:.1f}s")

    # Pre-encode prompts
    with torch.no_grad():
        pos_in = processor(text=POSITIVE_PROMPTS, return_tensors="pt", padding="max_length").to(device)
        neg_in = processor(text=NEGATIVE_PROMPTS, return_tensors="pt", padding="max_length").to(device)
        pos_tf = model.get_text_features(**pos_in)
        neg_tf = model.get_text_features(**neg_in)
        pos_normed = pos_tf / pos_tf.norm(dim=-1, keepdim=True)
        neg_normed = neg_tf / neg_tf.norm(dim=-1, keepdim=True)

    # Summary table for stdout
    print(f"\n{'Ep':>3} {'frame':>6} {'time':>6} {'pos':>6} {'neg':>6} {'prog':>6}")
    print("-" * 45)

    for ep_idx in ep_indices:
        video_path = dataset_root / "videos" / "chunk-000" / CAMERA_KEY / f"episode_{ep_idx:06d}.mp4"
        if not video_path.exists():
            print(f"  [skip ep {ep_idx}] missing video")
            continue

        frames, fidxs, T_total = decode_n_frames_uniform(video_path, args.n_frames)

        # Score
        with torch.no_grad():
            inputs = processor(images=[Image.fromarray(f) for f in frames],
                              return_tensors="pt").to(device)
            img_feat = model.get_image_features(**inputs)
            img_normed = img_feat / img_feat.norm(dim=-1, keepdim=True)
            pos_sim = (img_normed @ pos_normed.T).mean(dim=-1).float().cpu().numpy()
            neg_sim = (img_normed @ neg_normed.T).mean(dim=-1).float().cpu().numpy()
        progs = [score_to_reward(p, n) for p, n in zip(pos_sim, neg_sim)]
        scores = list(zip(pos_sim.tolist(), neg_sim.tolist(), progs))

        # Print row
        for fi, (p, n, pr) in zip(fidxs, scores):
            print(f"{ep_idx:>3} {fi:>6} {fi/fps:>5.1f}s {p:>6.3f} {n:>6.3f} {pr:>6.3f}")
        print(f"   (ep_total={T_total} frames = {T_total/fps:.1f}s)")

        # Save grid
        grid = make_grid(frames, scores, fidxs, fps=fps)
        out_path = out_dir / f"ep{ep_idx:03d}_grid.jpg"
        grid.save(out_path, quality=85)
        print(f"  saved {out_path}")

    print(f"\nDone. Eyeball the JPGs in {out_dir} — score should:")
    print("  - Be near 0 in early frames (arm idle / approaching)")
    print("  - Rise sharply when napkin is grasped + moved toward hand")
    print("  - Peak near 1.0 when napkin is clearly in human hand")
    print("  - If pattern is wrong, edit prompts.py and re-run.")


if __name__ == "__main__":
    main()
