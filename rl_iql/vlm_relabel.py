"""SigLIP-Large relabeling of SO-ARM101 napkin handoff dataset.

Pipeline:
1. Load LeRobot dataset (101 episodes × ~400 frames, 30fps, AV1-encoded videos)
2. For each episode, decode `front` camera, score every frame with SigLIP
3. Find SUCCESS frame: argmax of progress score within HARD WINDOW [10s, 20s]
   - User constraint: episodes are recorded up to 20s, task completes after 10s
   - Search ONLY in [frame 300, min(frame 600, episode_end)]
4. Truncate episode at success_frame + TAIL_BUFFER (drop idle tail)
5. Compute differential reward: r_t = score(t+1) - score(t), plus terminal bonus
6. Save transitions.npz with (state, action, reward, next_state, done, episode_id, frame_idx)
   - Frames NOT stored — reload from video at IQL training time via (episode_id, frame_idx)

Output:
    out_dir/transitions.npz       — all transitions, concat across episodes
    out_dir/episodes_meta.npz     — per-episode summary (success_frame, length, max_score)
    out_dir/scores_per_episode/   — raw SigLIP scores per ep (for debugging/replot)

Usage:
    cd D:\\soarm101\\rl_iql
    python vlm_relabel.py \\
        --dataset_root D:\\hf_cache\\lerobot\\Twu31\\so101_hand_blue_napkin \\
        --out_dir D:\\soarm101\\rl_iql\\relabeled_v1

Time on RTX 5060 Ti 16GB: ~5-15 min for all 101 episodes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

sys.path.insert(0, str(Path(__file__).parent))
from prompts import NEGATIVE_PROMPTS, POSITIVE_PROMPTS, score_to_reward


# ====== Hyperparameters ======
SIGLIP_MODEL_ID = "google/siglip-large-patch16-384"  # 652M params, ~2.5GB fp16
CAMERA_KEY = "observation.images.front"               # 'front' usually shows handoff better than 'handeye'
TAIL_BUFFER_FRAMES = 5                                 # keep N frames after detected success
TERMINAL_BONUS = 1.0                                   # add to final reward
SUCCESS_MIN_THRESHOLD = 0.5                            # if max score in window < this, log warning
VLM_BATCH_SIZE = 16                                    # frames per SigLIP forward (16 fits in ~3GB fp16)


def load_video_frames(video_path: Path) -> np.ndarray:
    """Decode an AV1 mp4 to (T, H, W, 3) uint8 ndarray via PyAV.

    Returns full episode in RAM (avg ~400 frames × 480×640×3 = ~370MB per ep — fine).
    """
    container = av.open(str(video_path))
    frames = []
    for frame in container.decode(video=0):
        frames.append(frame.to_ndarray(format="rgb24"))
    container.close()
    return np.stack(frames, axis=0)


def score_frames_with_siglip(
    frames: np.ndarray,  # (T, H, W, 3) uint8
    model,
    processor,
    pos_text_features: torch.Tensor,   # (P, D) pre-encoded
    neg_text_features: torch.Tensor,   # (N, D) pre-encoded
    device: str,
    batch_size: int = VLM_BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Score every frame. Returns (positive_scores, negative_scores) each shape (T,).

    Each score = mean cosine sim against the set of pos/neg prompts.
    Text features are pre-encoded once outside the loop — only image encode happens here.
    """
    T = len(frames)
    pos_out = np.zeros(T, dtype=np.float32)
    neg_out = np.zeros(T, dtype=np.float32)

    # Normalize text features once for cosine sim
    pos_normed = pos_text_features / pos_text_features.norm(dim=-1, keepdim=True)
    neg_normed = neg_text_features / neg_text_features.norm(dim=-1, keepdim=True)

    for start in range(0, T, batch_size):
        end = min(start + batch_size, T)
        batch_frames = [Image.fromarray(frames[i]) for i in range(start, end)]
        # SigLIP processor: resize + normalize
        inputs = processor(images=batch_frames, return_tensors="pt").to(device)
        with torch.no_grad():
            img_features = model.get_image_features(**inputs)  # (B, D)
        img_normed = img_features / img_features.norm(dim=-1, keepdim=True)

        # Cosine sim: (B, P) and (B, N), then mean over prompts
        pos_sim = (img_normed @ pos_normed.T).mean(dim=-1)  # (B,)
        neg_sim = (img_normed @ neg_normed.T).mean(dim=-1)
        pos_out[start:end] = pos_sim.float().cpu().numpy()
        neg_out[start:end] = neg_sim.float().cpu().numpy()

    return pos_out, neg_out


def find_success_frame(
    progress_scores: np.ndarray,  # (T,) in [0, 1]
    fps: int,
    min_time_s: float = 10.0,
    max_time_s: float = 20.0,
    min_threshold: float = SUCCESS_MIN_THRESHOLD,
) -> tuple[int, float, str]:
    """Find success frame in HARD window [min_time, max_time]. Returns (frame, max_score, status).

    status: 'ok' if max_score >= min_threshold, 'low_confidence' otherwise.
    If episode is shorter than min_time, status='too_short' and we use last frame.
    """
    T = len(progress_scores)
    lo = int(min_time_s * fps)
    hi = min(int(max_time_s * fps), T)

    if T <= lo:
        # Episode shorter than 10s — fall back to last frame
        return T - 1, float(progress_scores[T - 1]), "too_short"

    window = progress_scores[lo:hi]
    rel_idx = int(np.argmax(window))
    abs_idx = lo + rel_idx
    max_score = float(window[rel_idx])

    status = "ok" if max_score >= min_threshold else "low_confidence"
    return abs_idx, max_score, status


def load_episode_parquet(parquet_path: Path) -> dict:
    """Load one episode's state/action arrays from parquet."""
    table = pq.read_table(str(parquet_path))
    df = table.to_pandas()
    return {
        "state": np.stack(df["observation.state"].values).astype(np.float32),    # (T, 6)
        "action": np.stack(df["action"].values).astype(np.float32),               # (T, 6)
        "frame_index": df["frame_index"].values.astype(np.int64),                 # (T,)
        "episode_index": int(df["episode_index"].iloc[0]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", default=r"D:\hf_cache\lerobot\Twu31\so101_hand_blue_napkin")
    ap.add_argument("--out_dir", default=r"D:\soarm101\rl_iql\relabeled_v1")
    ap.add_argument("--episodes", default=None, help="Comma-sep ep indices, e.g. '0,5,10'. Default: all.")
    ap.add_argument("--siglip_model", default=SIGLIP_MODEL_ID)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=VLM_BATCH_SIZE)
    ap.add_argument("--save_scores", action="store_true", default=True,
                    help="Save per-episode score arrays for debugging (small)")
    args = ap.parse_args()

    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_scores:
        (out_dir / "scores_per_episode").mkdir(exist_ok=True)

    # === Load dataset metadata ===
    info = json.loads((dataset_root / "meta" / "info.json").read_text())
    fps = info["fps"]
    total_episodes = info["total_episodes"]
    print(f"Dataset: {total_episodes} episodes, {info['total_frames']} frames, {fps} fps")
    print(f"Hard success window: [{10}s, {20}s] = frames [{10*fps}, {20*fps}]")

    if args.episodes:
        ep_indices = [int(x) for x in args.episodes.split(",")]
    else:
        ep_indices = list(range(total_episodes))
    print(f"Processing {len(ep_indices)} episodes")

    # === Load SigLIP-Large ===
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"\nLoading SigLIP: {args.siglip_model}  (device={device})")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.siglip_model)
    model = AutoModel.from_pretrained(args.siglip_model, torch_dtype=torch.float16).to(device).eval()
    print(f"  loaded in {time.time()-t0:.1f}s")

    # === Pre-encode text prompts (one-time) ===
    print(f"\nEncoding {len(POSITIVE_PROMPTS)} positive + {len(NEGATIVE_PROMPTS)} negative prompts")
    with torch.no_grad():
        pos_inputs = processor(text=POSITIVE_PROMPTS, return_tensors="pt", padding="max_length").to(device)
        neg_inputs = processor(text=NEGATIVE_PROMPTS, return_tensors="pt", padding="max_length").to(device)
        pos_text_features = model.get_text_features(**pos_inputs)  # (P, D)
        neg_text_features = model.get_text_features(**neg_inputs)  # (N, D)
    print(f"  pos_text_features={pos_text_features.shape}, neg={neg_text_features.shape}")

    # === Per-episode loop ===
    all_transitions = {
        "state": [], "action": [], "reward": [], "next_state": [],
        "done": [], "episode_id": [], "frame_idx": [],
    }
    meta = {
        "episode_id": [], "raw_length": [], "truncated_length": [],
        "success_frame": [], "max_score": [], "status": [],
    }

    start_time = time.time()
    for i, ep_idx in enumerate(ep_indices):
        ep_str = f"episode_{ep_idx:06d}"
        parquet_path = dataset_root / "data" / "chunk-000" / f"{ep_str}.parquet"
        video_path = dataset_root / "videos" / "chunk-000" / CAMERA_KEY / f"{ep_str}.mp4"

        if not parquet_path.exists() or not video_path.exists():
            print(f"  [skip ep {ep_idx}] missing files")
            continue

        # Load
        ep_data = load_episode_parquet(parquet_path)
        T_state = len(ep_data["state"])
        frames = load_video_frames(video_path)
        T_video = len(frames)
        T = min(T_state, T_video)  # safety

        # SigLIP score every frame
        pos_scores, neg_scores = score_frames_with_siglip(
            frames[:T], model, processor, pos_text_features, neg_text_features,
            device=device, batch_size=args.batch_size,
        )
        # Combine to [0, 1] progress signal
        progress = np.array([score_to_reward(p, n) for p, n in zip(pos_scores, neg_scores)],
                            dtype=np.float32)

        # Find success frame in hard window
        success_frame, max_score, status = find_success_frame(progress, fps=fps)
        truncate_to = min(T, success_frame + TAIL_BUFFER_FRAMES + 1)  # inclusive of buffer

        if args.save_scores:
            np.savez(
                out_dir / "scores_per_episode" / f"{ep_str}.npz",
                pos_scores=pos_scores, neg_scores=neg_scores, progress=progress,
                success_frame=success_frame, status=status,
            )

        # Truncate
        ep_state = ep_data["state"][:truncate_to]
        ep_action = ep_data["action"][:truncate_to]
        ep_progress = progress[:truncate_to]

        # Build transitions (s_t, a_t, r_t, s_{t+1}, done_t) for t in [0, truncate_to-1)
        n_trans = truncate_to - 1
        if n_trans <= 0:
            print(f"  [warn ep {ep_idx}] truncate_to={truncate_to}, no transitions")
            continue

        # Differential reward: r_t = progress(t+1) - progress(t)
        diff_reward = ep_progress[1:n_trans+1] - ep_progress[:n_trans]
        # Terminal bonus on last transition (which leads to success frame)
        diff_reward[-1] += TERMINAL_BONUS

        all_transitions["state"].append(ep_state[:n_trans])
        all_transitions["action"].append(ep_action[:n_trans])
        all_transitions["reward"].append(diff_reward.astype(np.float32))
        all_transitions["next_state"].append(ep_state[1:n_trans+1])
        done = np.zeros(n_trans, dtype=np.bool_)
        done[-1] = True
        all_transitions["done"].append(done)
        all_transitions["episode_id"].append(np.full(n_trans, ep_idx, dtype=np.int32))
        all_transitions["frame_idx"].append(np.arange(n_trans, dtype=np.int32))

        meta["episode_id"].append(ep_idx)
        meta["raw_length"].append(T)
        meta["truncated_length"].append(truncate_to)
        meta["success_frame"].append(success_frame)
        meta["max_score"].append(max_score)
        meta["status"].append(status)

        elapsed = time.time() - start_time
        eta = elapsed / (i+1) * (len(ep_indices) - i - 1)
        print(f"  [{i+1}/{len(ep_indices)}] ep {ep_idx}: T={T} success@{success_frame} "
              f"({success_frame/fps:.1f}s) max_score={max_score:.3f} status={status} "
              f"trunc={truncate_to} | r_sum={diff_reward.sum():.3f} | "
              f"elapsed={elapsed:.0f}s ETA={eta:.0f}s")

    # === Concat + save ===
    print(f"\nConcatenating {len(meta['episode_id'])} episodes...")
    out_transitions = {k: np.concatenate(v, axis=0) for k, v in all_transitions.items()}
    out_meta = {k: np.array(v) for k, v in meta.items()}

    np.savez(out_dir / "transitions.npz", **out_transitions)
    np.savez(out_dir / "episodes_meta.npz", **out_meta)

    # === Summary ===
    N = len(out_transitions["state"])
    print(f"\n========== Summary ==========")
    print(f"Total transitions: {N}")
    print(f"State dim: {out_transitions['state'].shape[1]}")
    print(f"Action dim: {out_transitions['action'].shape[1]}")
    print(f"Reward mean/std: {out_transitions['reward'].mean():.4f} / {out_transitions['reward'].std():.4f}")
    print(f"Reward min/max: {out_transitions['reward'].min():.3f} / {out_transitions['reward'].max():.3f}")
    print(f"Episodes processed: {len(meta['episode_id'])}")
    print(f"  status 'ok': {sum(1 for s in meta['status'] if s == 'ok')}")
    print(f"  status 'low_confidence': {sum(1 for s in meta['status'] if s == 'low_confidence')}")
    print(f"  status 'too_short': {sum(1 for s in meta['status'] if s == 'too_short')}")
    print(f"Success frame distribution (sec):")
    success_sec = np.array(meta["success_frame"]) / fps
    print(f"  min={success_sec.min():.1f}  median={np.median(success_sec):.1f}  max={success_sec.max():.1f}")
    print(f"Truncated length distribution (frames):")
    print(f"  mean={np.mean(meta['truncated_length']):.0f}  "
          f"min={min(meta['truncated_length'])}  max={max(meta['truncated_length'])}")
    print(f"\nTotal time: {(time.time()-start_time)/60:.1f} min")
    print(f"Outputs in: {out_dir}")


if __name__ == "__main__":
    main()
