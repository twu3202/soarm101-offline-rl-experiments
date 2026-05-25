"""Qwen2.5-VL relabeling of SO-ARM101 napkin handoff dataset (replaces vlm_relabel.py).

Pipeline:
1. Load LeRobot dataset (101 episodes × 401 frames = 40k frames, 30fps)
2. For each episode, decode `front` camera, score every Nth frame with Qwen2.5-VL
   - Use 5-phase classifier with logit-based soft scoring (single forward / frame)
   - Subsample by FRAME_STRIDE (default 3 → score every 0.1s) then linear interpolate
3. Find SUCCESS frame: argmax of progress score within HARD WINDOW [7s, 13.4s]
4. Truncate episode at success_frame + TAIL_BUFFER (drop idle tail if any)
5. Compute differential reward + terminal bonus
6. Save transitions.npz (state/action/reward/next_state/done/episode_id/frame_idx)

Output:
    out_dir/transitions.npz       — concat across episodes, ready for IQL
    out_dir/episodes_meta.npz     — per-episode summary
    out_dir/scores_per_episode/   — per-frame phase probs + progress (debug)

Time estimate (RTX 5060 Ti 16GB, Qwen2.5-VL-3B):
    ~300ms/frame × 40k frames / FRAME_STRIDE=3 ≈ 65 min
    or with FRAME_STRIDE=1 (no subsample): ~3.3 hours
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
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).parent))
from qwen_prompts import (
    build_phase_prompt,
    expected_progress,
    phase_letters,
    PHASES,
)


# ====== Hyperparameters ======
QWEN_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
CAMERA_KEY = "observation.images.front"

# Hard success-frame search window (user constraint: success between 7s-13.4s)
SUCCESS_WINDOW_MIN_S = 7.0
SUCCESS_WINDOW_MAX_S = 13.4

TAIL_BUFFER_FRAMES = 5            # keep N frames past detected success
TERMINAL_BONUS = 1.0              # added to last transition's reward
SUCCESS_MIN_THRESHOLD = 0.6       # if max progress in window < this → low_confidence

# Subsample for VLM (score every Nth frame, linear-interpolate the rest).
# Task evolves slowly (objects don't teleport in 100ms), so 3 is safe.
FRAME_STRIDE = 3                  # at 30fps, score every 0.1s


def load_video_frames(video_path: Path) -> np.ndarray:
    container = av.open(str(video_path))
    frames = []
    for frame in container.decode(video=0):
        frames.append(frame.to_ndarray(format="rgb24"))
    container.close()
    return np.stack(frames, axis=0)


def load_episode_parquet(parquet_path: Path) -> dict:
    table = pq.read_table(str(parquet_path))
    df = table.to_pandas()
    return {
        "state": np.stack(df["observation.state"].values).astype(np.float32),
        "action": np.stack(df["action"].values).astype(np.float32),
        "frame_index": df["frame_index"].values.astype(np.int64),
        "episode_index": int(df["episode_index"].iloc[0]),
    }


def get_letter_token_ids(processor) -> dict[str, int]:
    tokenizer = processor.tokenizer
    out = {}
    for L in phase_letters():
        ids_space = tokenizer.encode(f" {L}", add_special_tokens=False)
        ids_nospace = tokenizer.encode(L, add_special_tokens=False)
        if len(ids_space) == 1:
            out[L] = ids_space[0]
        elif len(ids_nospace) == 1:
            out[L] = ids_nospace[0]
        else:
            out[L] = ids_nospace[0]
    return out


@torch.no_grad()
def score_frame_phase(
    pil_image: Image.Image,
    model,
    processor,
    prompt_text: str,
    letter_token_ids: dict[str, int],
    device: str,
) -> tuple[dict[str, float], float]:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[pil_image], padding=True, return_tensors="pt").to(device)
    outputs = model(**inputs)
    next_token_logits = outputs.logits[0, -1, :]
    letters = phase_letters()
    letter_logits = torch.tensor(
        [next_token_logits[letter_token_ids[L]].item() for L in letters]
    )
    probs = torch.softmax(letter_logits, dim=-1).numpy()
    phase_probs = {L: float(p) for L, p in zip(letters, probs)}
    return phase_probs, expected_progress(phase_probs)


def score_video_with_qwen(
    frames: np.ndarray,
    model, processor, prompt_text, letter_token_ids, device,
    stride: int = FRAME_STRIDE,
) -> tuple[np.ndarray, np.ndarray]:
    """Score every `stride`-th frame, linear-interpolate skipped frames.

    Returns:
        progress: (T,) float in [0, 1]
        phase_probs_matrix: (T, 5) — interpolated per-phase probs
    """
    T = len(frames)
    sampled_idx = list(range(0, T, stride))
    if sampled_idx[-1] != T - 1:
        sampled_idx.append(T - 1)

    letters = phase_letters()
    sampled_progress = np.zeros(len(sampled_idx), dtype=np.float32)
    sampled_phase = np.zeros((len(sampled_idx), len(letters)), dtype=np.float32)

    for i, fi in enumerate(sampled_idx):
        pil = Image.fromarray(frames[fi])
        phase_probs, prog = score_frame_phase(
            pil, model, processor, prompt_text, letter_token_ids, device
        )
        sampled_progress[i] = prog
        for j, L in enumerate(letters):
            sampled_phase[i, j] = phase_probs[L]

    # Linear interpolate skipped frames
    all_idx = np.arange(T)
    progress_full = np.interp(all_idx, sampled_idx, sampled_progress).astype(np.float32)
    phase_full = np.zeros((T, len(letters)), dtype=np.float32)
    for j in range(len(letters)):
        phase_full[:, j] = np.interp(all_idx, sampled_idx, sampled_phase[:, j])

    return progress_full, phase_full


def find_success_frame(
    progress: np.ndarray, fps: int,
    min_time_s: float = SUCCESS_WINDOW_MIN_S,
    max_time_s: float = SUCCESS_WINDOW_MAX_S,
    min_threshold: float = SUCCESS_MIN_THRESHOLD,
) -> tuple[int, float, str]:
    T = len(progress)
    lo = int(min_time_s * fps)
    hi = min(int(max_time_s * fps), T)
    if T <= lo:
        return T - 1, float(progress[T - 1]), "too_short"
    window = progress[lo:hi]
    rel_idx = int(np.argmax(window))
    abs_idx = lo + rel_idx
    max_score = float(window[rel_idx])
    status = "ok" if max_score >= min_threshold else "low_confidence"
    return abs_idx, max_score, status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", default=r"D:\hf_cache\lerobot\Twu31\so101_hand_blue_napkin")
    ap.add_argument("--out_dir", default=r"D:\soarm101\rl_iql\relabeled_qwen_v1")
    ap.add_argument("--episodes", default=None, help="Comma-sep ep indices. Default: all.")
    ap.add_argument("--qwen_model", default=QWEN_MODEL_ID)
    ap.add_argument("--stride", type=int, default=FRAME_STRIDE,
                    help="Score every Nth frame, interpolate the rest")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scores_per_episode").mkdir(exist_ok=True)

    info = json.loads((dataset_root / "meta" / "info.json").read_text())
    fps = info["fps"]
    total_episodes = info["total_episodes"]
    print(f"Dataset: {total_episodes} episodes, {info['total_frames']} frames @ {fps}fps")
    print(f"Hard success window: [{SUCCESS_WINDOW_MIN_S}s, {SUCCESS_WINDOW_MAX_S}s] "
          f"= frames [{int(SUCCESS_WINDOW_MIN_S*fps)}, {int(SUCCESS_WINDOW_MAX_S*fps)}]")
    print(f"Frame stride: {args.stride} → score every {args.stride/fps*1000:.0f}ms")

    if args.episodes:
        ep_indices = [int(x) for x in args.episodes.split(",")]
    else:
        ep_indices = list(range(total_episodes))
    print(f"Processing {len(ep_indices)} episodes")

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"\nLoading Qwen2.5-VL: {args.qwen_model} on {device}")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.qwen_model)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.qwen_model, torch_dtype=torch.bfloat16, device_map=device
    ).eval()
    print(f"  loaded in {time.time()-t0:.1f}s  VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB")

    letter_token_ids = get_letter_token_ids(processor)
    prompt_text = build_phase_prompt()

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
        if not (parquet_path.exists() and video_path.exists()):
            print(f"  [skip ep {ep_idx}] missing files")
            continue

        ep_data = load_episode_parquet(parquet_path)
        frames = load_video_frames(video_path)
        T = min(len(ep_data["state"]), len(frames))

        ep_t0 = time.time()
        progress, phase_probs = score_video_with_qwen(
            frames[:T], model, processor, prompt_text, letter_token_ids,
            device=device, stride=args.stride,
        )
        scoring_time = time.time() - ep_t0

        success_frame, max_score, status = find_success_frame(progress, fps=fps)
        truncate_to = min(T, success_frame + TAIL_BUFFER_FRAMES + 1)

        np.savez(
            out_dir / "scores_per_episode" / f"{ep_str}.npz",
            progress=progress, phase_probs=phase_probs,
            success_frame=success_frame, status=status,
        )

        ep_state = ep_data["state"][:truncate_to]
        ep_action = ep_data["action"][:truncate_to]
        ep_progress = progress[:truncate_to]

        n_trans = truncate_to - 1
        if n_trans <= 0:
            print(f"  [warn ep {ep_idx}] no transitions")
            continue

        diff_reward = (ep_progress[1:n_trans+1] - ep_progress[:n_trans]).astype(np.float32)
        diff_reward[-1] += TERMINAL_BONUS

        all_transitions["state"].append(ep_state[:n_trans])
        all_transitions["action"].append(ep_action[:n_trans])
        all_transitions["reward"].append(diff_reward)
        all_transitions["next_state"].append(ep_state[1:n_trans+1])
        done = np.zeros(n_trans, dtype=np.bool_); done[-1] = True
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
        print(f"  [{i+1}/{len(ep_indices)}] ep {ep_idx}: T={T} "
              f"success@{success_frame}({success_frame/fps:.1f}s) "
              f"max_prog={max_score:.3f} status={status} trunc={truncate_to} | "
              f"r_sum={diff_reward.sum():.2f} | scoring={scoring_time:.1f}s "
              f"elapsed={elapsed/60:.1f}min ETA={eta/60:.1f}min")

    print(f"\nConcatenating {len(meta['episode_id'])} episodes...")
    out_transitions = {k: np.concatenate(v, axis=0) for k, v in all_transitions.items()}
    out_meta = {k: np.array(v) for k, v in meta.items()}
    np.savez(out_dir / "transitions.npz", **out_transitions)
    np.savez(out_dir / "episodes_meta.npz", **out_meta)

    N = len(out_transitions["state"])
    print(f"\n========== Summary ==========")
    print(f"Total transitions: {N}")
    print(f"Reward: mean={out_transitions['reward'].mean():.4f} std={out_transitions['reward'].std():.4f} "
          f"min={out_transitions['reward'].min():.3f} max={out_transitions['reward'].max():.3f}")
    print(f"Episodes: {len(meta['episode_id'])}")
    print(f"  ok: {sum(1 for s in meta['status'] if s=='ok')}")
    print(f"  low_confidence: {sum(1 for s in meta['status'] if s=='low_confidence')}")
    print(f"  too_short: {sum(1 for s in meta['status'] if s=='too_short')}")
    succ_sec = np.array(meta['success_frame']) / fps
    print(f"Success frame (sec): min={succ_sec.min():.1f}  median={np.median(succ_sec):.1f}  max={succ_sec.max():.1f}")
    print(f"Truncated length: mean={np.mean(meta['truncated_length']):.0f}  "
          f"min={min(meta['truncated_length'])}  max={max(meta['truncated_length'])}")
    print(f"\nTotal time: {(time.time()-start_time)/60:.1f} min")
    print(f"Outputs in: {out_dir}")


if __name__ == "__main__":
    main()
