"""Query SmolVLA v2 in CHUNK MODE — matches real deployment.

V1 (per-frame query) was 240ms/frame × 36k frames = ~144 min. Wasteful, because
SmolVLA's `predict_action_chunk` returns 50 actions per call — but per-frame mode
threw away 49 of them.

V2 (this file) queries SmolVLA every `n_action_steps` (=50) frames and uses the
entire chunk. This matches the actual real-arm deployment behavior:
  - At frame 0:  SmolVLA(state[0])  → chunk_0[0..49]   → base_action[0..49]
  - At frame 50: SmolVLA(state[50]) → chunk_1[0..49]   → base_action[50..99]
  - ... etc

Number of queries per episode ≈ ceil(T / 50) ≈ 8 (vs 400 in v1) → ~50× speedup.

Output schema same as v1: base_actions.npz with (base_actions, ep_id, offset, length).

Usage:
    cd D:\\soarm101\\rl_residual
    python extract_smolvla_actions.py

Time estimate (RTX 5060 Ti):
  101 episodes × ~8 queries × ~250ms ≈ 3-5 min
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch


DATASET_ROOT = Path(r"D:\hf_cache\lerobot\Twu31\so101_hand_blue_napkin")
CAMERAS = ["observation.images.front", "observation.images.handeye"]
TASK_TEXT = "Hand me the blue napkin"


def decode_video(video_path: Path) -> np.ndarray:
    container = av.open(str(video_path))
    frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    container.close()
    return np.stack(frames, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smolvla_ckpt",
                    default=r"D:\soarm101\outputs\smolvla_napkin_v2\checkpoints\160000\pretrained_model")
    ap.add_argument("--episodes_meta",
                    default=r"D:\soarm101\rl_iql\relabeled_state_v3\episodes_meta.npz")
    ap.add_argument("--out", default=r"D:\soarm101\rl_residual\base_actions.npz")
    ap.add_argument("--task_text", default=TASK_TEXT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--episodes", default=None)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    meta = np.load(args.episodes_meta)
    ep_ids = meta["episode_id"]
    trunc_lens = meta["truncated_length"]
    if args.episodes:
        target = set(int(x) for x in args.episodes.split(","))
        mask = np.array([int(e) in target for e in ep_ids])
        ep_ids = ep_ids[mask]; trunc_lens = trunc_lens[mask]
    print(f"Episodes: {len(ep_ids)}  total frames: {int(trunc_lens.sum())}")

    print(f"\nLoading SmolVLA v2: {args.smolvla_ckpt}")
    t0 = time.time()
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    policy = SmolVLAPolicy.from_pretrained(args.smolvla_ckpt)
    policy.eval().to(device)
    chunk_size = policy.config.n_action_steps  # 50
    print(f"  loaded in {time.time()-t0:.1f}s  VRAM: {torch.cuda.memory_allocated()/1e9:.2f}GB")
    print(f"  chunk_size={chunk_size}")

    total_queries_est = int(np.ceil(trunc_lens / chunk_size).sum())
    print(f"  estimated total queries: {total_queries_est}  "
          f"(vs {int(trunc_lens.sum())} in per-frame mode)  "
          f"≈ {trunc_lens.sum() / total_queries_est:.1f}× speedup")

    all_base_actions = []
    index_map = {}
    cursor = 0
    start_time = time.time()

    for i, (ep_idx, trunc) in enumerate(zip(ep_ids.tolist(), trunc_lens.tolist())):
        pq_path = DATASET_ROOT / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet"
        df = pq.read_table(str(pq_path)).to_pandas()
        states = np.stack(df["observation.state"].values).astype(np.float32)[:trunc]

        cam_videos = {}
        for cam in CAMERAS:
            vpath = DATASET_ROOT / "videos" / "chunk-000" / cam / f"episode_{ep_idx:06d}.mp4"
            cam_videos[cam] = decode_video(vpath)[:trunc]

        ep_base_actions = np.zeros((trunc, 6), dtype=np.float32)
        ep_t0 = time.time()
        n_queries = 0

        # Query every chunk_size frames
        for query_t in range(0, trunc, chunk_size):
            policy.reset()
            batch = {
                "observation.state": torch.as_tensor(states[query_t:query_t+1],
                                                     device=device, dtype=torch.float32),
                "task": [args.task_text],
            }
            for cam in CAMERAS:
                img = cam_videos[cam][query_t]
                img_t = torch.as_tensor(img, device=device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                batch[cam] = img_t

            chunk = policy.predict_action_chunk(batch)  # (1, 50, 6)
            chunk_np = chunk[0, :, :6].cpu().numpy()    # (50, 6)
            # How many frames does this chunk cover?
            n_cover = min(chunk_size, trunc - query_t)
            ep_base_actions[query_t : query_t + n_cover] = chunk_np[:n_cover]
            n_queries += 1

        ep_elapsed = time.time() - ep_t0
        index_map[int(ep_idx)] = (cursor, trunc)
        all_base_actions.append(ep_base_actions)
        cursor += trunc

        elapsed = time.time() - start_time
        eta = elapsed / (i+1) * (len(ep_ids) - i - 1)
        per_query = ep_elapsed / max(n_queries, 1) * 1000
        print(f"  [{i+1}/{len(ep_ids)}] ep {ep_idx}: trunc={trunc} "
              f"queries={n_queries}  per_query={per_query:.0f}ms  "
              f"ep_time={ep_elapsed:.1f}s  elapsed={elapsed:.1f}s  "
              f"ETA={eta:.1f}s  VRAM={torch.cuda.memory_allocated()/1e9:.1f}GB")

    print(f"\nConcatenating {len(all_base_actions)} episode arrays...")
    base_actions = np.concatenate(all_base_actions, axis=0).astype(np.float32)
    ep_id_arr = np.array(list(index_map.keys()), dtype=np.int32)
    offset_arr = np.array([v[0] for v in index_map.values()], dtype=np.int64)
    length_arr = np.array([v[1] for v in index_map.values()], dtype=np.int32)

    np.savez(out_path,
             base_actions=base_actions,
             ep_id=ep_id_arr, offset=offset_arr, length=length_arr,
             task_text=args.task_text, chunk_size=chunk_size)
    print(f"\nSaved {out_path}")
    print(f"  base_actions shape: {base_actions.shape}  ({base_actions.nbytes/1e6:.1f} MB)")
    print(f"  total time: {(time.time()-start_time)/60:.2f} min  "
          f"(vs ~144 min in per-frame mode)")


if __name__ == "__main__":
    main()
