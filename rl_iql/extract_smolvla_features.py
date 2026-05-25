"""Extract SmolVLA v2 vision encoder features for every frame in the dataset.

Why: state-only IQL plateaus at BC because 6D qpos has no info about napkin/hand
positions. SmolVLA v2 already has a vision encoder (frozen SmolVLM-2 / SigLIP)
trained for the SAME task. We extract its features once and use them to augment
the IQL state from 6D → (6 + vision_feat_dim).

Pipeline per episode (using truncated lengths from state_relabel.py):
1. Load front + handeye video, decode all frames
2. Batch-feed images through SmolVLA's `vlm_with_expert.embed_image()`
3. Mean-pool patches → (hidden_dim,) per camera
4. Concatenate front + handeye → (2 × hidden_dim,)

Output: D:\\soarm101\\rl_iql\\relabeled_state_v1\\vision_features.npz
        keys: features (N_unique_frames, feat_dim), index_map (ep_id, frame_idx) → row

Then a separate "augment" step combines transitions.npz state with these features
to produce transitions_vision.npz with state shape (N, 6 + feat_dim).

Usage:
    cd D:\\soarm101\\rl_iql
    python extract_smolvla_features.py \\
        --smolvla_ckpt D:\\soarm101\\outputs\\smolvla_napkin_v2\\checkpoints\\160000\\pretrained_model \\
        --transitions D:\\soarm101\\rl_iql\\relabeled_state_v1\\transitions.npz \\
        --episodes_meta D:\\soarm101\\rl_iql\\relabeled_state_v1\\episodes_meta.npz \\
        --out D:\\soarm101\\rl_iql\\relabeled_state_v1\\vision_features.npz

Time estimate (RTX 5060 Ti 16GB, batch=8):
    ~36k frames × 2 cameras / batch / 0.05s ≈ 30-60 min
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


DATASET_ROOT = Path(r"D:\hf_cache\lerobot\Twu31\so101_hand_blue_napkin")
CAMERAS = ["observation.images.front", "observation.images.handeye"]
RESIZE = (512, 512)  # SmolVLA's resize_imgs_with_padding


def resize_with_pad(img: torch.Tensor, height: int, width: int, pad_value: float = 0.0) -> torch.Tensor:
    """Replicate LeRobot's resize_with_pad: keep aspect ratio, pad to target.

    Input: (B, 3, H, W) float in [0, 1].
    Output: (B, 3, target_h, target_w).
    """
    import torch.nn.functional as F
    B, C, H, W = img.shape
    ratio = min(height / H, width / W)
    new_h = int(round(H * ratio))
    new_w = int(round(W * ratio))
    img_resized = F.interpolate(img, size=(new_h, new_w), mode="bilinear", align_corners=False)
    pad_h = height - new_h
    pad_w = width - new_w
    # (left, right, top, bottom)
    img_padded = F.pad(img_resized, (0, pad_w, 0, pad_h), value=pad_value)
    return img_padded


def decode_video_to_tensor(video_path: Path) -> np.ndarray:
    """Decode AV1 mp4 → (T, H, W, 3) uint8."""
    container = av.open(str(video_path))
    frames = []
    for frame in container.decode(video=0):
        frames.append(frame.to_ndarray(format="rgb24"))
    container.close()
    return np.stack(frames, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smolvla_ckpt",
                    default=r"D:\soarm101\outputs\smolvla_napkin_v2\checkpoints\160000\pretrained_model")
    ap.add_argument("--episodes_meta",
                    default=r"D:\soarm101\rl_iql\relabeled_state_v1\episodes_meta.npz")
    ap.add_argument("--out",
                    default=r"D:\soarm101\rl_iql\relabeled_state_v1\vision_features.npz")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--episodes", default=None, help="Comma-sep ep indices. Default: all.")
    ap.add_argument("--cameras", default=",".join(CAMERAS),
                    help="Comma-sep camera keys. Each adds hidden_dim to feature size.")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cameras = args.cameras.split(",")
    print(f"Cameras: {cameras}")

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # === Load truncation info ===
    meta = np.load(args.episodes_meta)
    ep_ids = meta["episode_id"]
    trunc_lens = meta["truncated_length"]
    print(f"Episodes: {len(ep_ids)}")
    total_frames = int(trunc_lens.sum())
    print(f"Total frames to encode: {total_frames}  × {len(cameras)} cameras = {total_frames*len(cameras)} encoder calls")

    # === Load SmolVLA policy ===
    print(f"\nLoading SmolVLA v2 from {args.smolvla_ckpt}")
    t0 = time.time()
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    policy = SmolVLAPolicy.from_pretrained(args.smolvla_ckpt)
    policy.eval()
    policy.to(device)
    vlm = policy.model.vlm_with_expert  # SmolVLMWithExpertModel
    print(f"  loaded in {time.time()-t0:.1f}s")
    print(f"  VRAM after load: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # === Probe feature dim with a dummy image ===
    with torch.no_grad():
        dummy = torch.zeros(1, 3, *RESIZE, device=device) * 2.0 - 1.0  # [-1, 1]
        dummy = dummy.to(dtype=next(vlm.parameters()).dtype)
        emb = vlm.embed_image(dummy)
        hidden_dim = emb.shape[-1]
        n_patches = emb.shape[1]
    print(f"  vision encoder output: (1, n_patches={n_patches}, hidden_dim={hidden_dim})")
    print(f"  per-frame feature dim (after mean-pool × {len(cameras)} cameras): {hidden_dim * len(cameras)}")

    # === Determine target episodes ===
    if args.episodes:
        target_eps = [int(x) for x in args.episodes.split(",")]
    else:
        target_eps = ep_ids.tolist()
    target_eps_set = set(target_eps)

    # === Storage: features and index map ===
    # Index map: ep_id → (start_offset, length)
    # features layout: concatenated rows, one per (episode, frame_idx) in episode order
    all_features = []
    index_map = {}  # {ep_id: start_offset}
    cursor = 0

    start_time = time.time()
    encoder_dtype = next(vlm.parameters()).dtype

    for ep_idx, trunc in zip(ep_ids.tolist(), trunc_lens.tolist()):
        if ep_idx not in target_eps_set:
            continue
        # Decode both cameras
        cam_videos = {}
        for cam in cameras:
            vpath = DATASET_ROOT / "videos" / "chunk-000" / cam / f"episode_{ep_idx:06d}.mp4"
            if not vpath.exists():
                print(f"  [warn ep {ep_idx}] missing video {cam}")
                cam_videos[cam] = None
            else:
                cam_videos[cam] = decode_video_to_tensor(vpath)[:trunc]  # (T, H, W, 3) uint8

        # For each camera, batch through encoder, mean-pool to (T, hidden_dim)
        per_cam_feats = []
        for cam in cameras:
            video = cam_videos[cam]
            if video is None:
                per_cam_feats.append(np.zeros((trunc, hidden_dim), dtype=np.float32))
                continue
            # Convert to (T, 3, H, W) float in [0, 1]
            video_t = torch.from_numpy(video).to(device).permute(0, 3, 1, 2).float() / 255.0
            # Resize + pad to 512x512, then normalize to [-1, 1]
            video_t = resize_with_pad(video_t, *RESIZE)
            video_t = video_t * 2.0 - 1.0
            video_t = video_t.to(dtype=encoder_dtype)

            cam_feats = torch.empty(trunc, hidden_dim, device=device, dtype=torch.float32)
            with torch.no_grad():
                for start in range(0, trunc, args.batch_size):
                    end = min(start + args.batch_size, trunc)
                    batch = video_t[start:end]
                    emb = vlm.embed_image(batch)  # (B, n_patches, hidden_dim)
                    pooled = emb.mean(dim=1).float()  # (B, hidden_dim)
                    cam_feats[start:end] = pooled
            per_cam_feats.append(cam_feats.cpu().numpy())

        # Concatenate across cameras → (T, hidden_dim × n_cams)
        ep_feat = np.concatenate(per_cam_feats, axis=-1)
        index_map[int(ep_idx)] = (cursor, trunc)
        all_features.append(ep_feat)
        cursor += trunc

        elapsed = time.time() - start_time
        done_idx = list(index_map.keys()).index(int(ep_idx)) + 1
        total = len(target_eps)
        eta = elapsed / done_idx * (total - done_idx)
        print(f"  [{done_idx}/{total}] ep {ep_idx}: trunc={trunc}  "
              f"feat_shape={ep_feat.shape}  "
              f"elapsed={elapsed/60:.1f}min  ETA={eta/60:.1f}min  "
              f"VRAM={torch.cuda.memory_allocated()/1e9:.1f}GB")

    # === Concat + save ===
    print(f"\nConcatenating {len(all_features)} episode feature arrays...")
    features = np.concatenate(all_features, axis=0).astype(np.float32)
    # index_map → two arrays
    ep_id_arr = np.array(list(index_map.keys()), dtype=np.int32)
    offset_arr = np.array([v[0] for v in index_map.values()], dtype=np.int64)
    length_arr = np.array([v[1] for v in index_map.values()], dtype=np.int32)

    np.savez(out_path,
             features=features,
             ep_id=ep_id_arr,
             offset=offset_arr,
             length=length_arr,
             hidden_dim=np.array(hidden_dim),
             n_cameras=np.array(len(cameras)))
    print(f"\nSaved {out_path}")
    print(f"  features shape: {features.shape}  dtype: {features.dtype}")
    print(f"  size on disk: {features.nbytes/1e6:.1f} MB")
    print(f"  total time: {(time.time()-start_time)/60:.1f} min")


if __name__ == "__main__":
    main()
