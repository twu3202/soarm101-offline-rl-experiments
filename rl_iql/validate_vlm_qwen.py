"""Sanity-check Qwen2.5-VL phase classification before full relabel.

Same purpose as validate_vlm.py (SigLIP version) but uses Qwen2.5-VL with
5-phase logit-based soft scoring. Outputs annotated JPG grid per episode.

Usage:
    cd D:\\soarm101\\rl_iql
    python validate_vlm_qwen.py --episodes 0,25,50,75,100 --n_frames 12 \\
        --out_dir D:\\soarm101\\rl_iql\\validate_qwen_v1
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
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).parent))
from qwen_prompts import (
    build_phase_prompt,
    expected_progress,
    phase_letters,
    PHASES,
)

QWEN_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"  # 3B fits comfortably on 16GB
CAMERA_KEY = "observation.images.front"


def decode_n_frames_uniform(video_path: Path, n: int) -> tuple[list[np.ndarray], list[int], int]:
    container = av.open(str(video_path))
    all_frames = []
    for frame in container.decode(video=0):
        all_frames.append(frame.to_ndarray(format="rgb24"))
    container.close()
    T = len(all_frames)
    idxs = np.linspace(0, T - 1, n, dtype=int).tolist()
    return [all_frames[i] for i in idxs], idxs, T


@torch.no_grad()
def score_frame_phase(
    pil_image: Image.Image,
    model,
    processor,
    prompt_text: str,
    letter_token_ids: dict[str, int],
    device: str,
) -> tuple[dict[str, float], float]:
    """Single Qwen forward pass → (phase_probs_dict, expected_progress)."""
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

    # Forward to get logits at the next-token position (the answer letter)
    outputs = model(**inputs)
    # Logits at the very last position predict the next token (i.e. the model's answer)
    next_token_logits = outputs.logits[0, -1, :]  # (vocab,)

    # Subset to our phase letters
    letters = phase_letters()
    letter_logits = torch.tensor(
        [next_token_logits[letter_token_ids[L]].item() for L in letters]
    )
    probs = torch.softmax(letter_logits, dim=-1).numpy()
    phase_probs = {L: float(p) for L, p in zip(letters, probs)}
    progress = expected_progress(phase_probs)
    return phase_probs, progress


def get_letter_token_ids(processor) -> dict[str, int]:
    """Map A/B/C/D/E to their first-token ids in Qwen's tokenizer.

    Qwen tokenizes single capital letters as single tokens (usually with leading space).
    We try both " A" and "A" and pick whichever gives a unique single-token encoding.
    """
    tokenizer = processor.tokenizer
    out = {}
    for L in phase_letters():
        # Try with leading space first (most common after "Answer with a single letter...")
        ids_space = tokenizer.encode(f" {L}", add_special_tokens=False)
        ids_nospace = tokenizer.encode(L, add_special_tokens=False)
        # Use whichever is single-token; prefer leading-space variant
        if len(ids_space) == 1:
            out[L] = ids_space[0]
        elif len(ids_nospace) == 1:
            out[L] = ids_nospace[0]
        else:
            # Fall back to first token of nospace encoding
            out[L] = ids_nospace[0]
    return out


def make_grid(frames, scores, frame_indices, fps, n_cols=4):
    n = len(frames)
    n_rows = (n + n_cols - 1) // n_cols
    h, w = frames[0].shape[:2]
    H_per_row = h + 70  # taller bar for phase distribution
    grid = Image.new("RGB", (w * n_cols, H_per_row * n_rows), color=(20, 20, 20))
    try:
        font = ImageFont.truetype("arial.ttf", 14)
        font_small = ImageFont.truetype("arial.ttf", 11)
    except OSError:
        font = ImageFont.load_default()
        font_small = font
    for i, (img, (phase_probs, prog), fi) in enumerate(zip(frames, scores, frame_indices)):
        r, c = divmod(i, n_cols)
        cell = Image.fromarray(img)
        grid.paste(cell, (c * w, r * H_per_row))
        bar = Image.new("RGB", (w, 70), color=(40, 40, 40))
        d = ImageDraw.Draw(bar)
        t_sec = fi / fps
        # Top line: time + prog
        color = (int(255 * (1 - prog)), int(255 * prog), 50)
        d.text((6, 2), f"f={fi} ({t_sec:.1f}s)  prog={prog:.3f}", fill=color, font=font)
        # Progress bar
        d.rectangle([(0, 22), (int(w * prog), 32)], fill=color)
        # Bottom: per-phase prob (A: 0.05  B: 0.10  ...)
        probs_str = "  ".join(f"{L}:{phase_probs[L]:.2f}" for L in phase_letters())
        d.text((6, 38), probs_str, fill=(200, 200, 200), font=font_small)
        # Show "winning" letter big
        top_letter = max(phase_probs, key=phase_probs.get)
        d.text((w - 30, 50), f"→{top_letter}", fill=color, font=font)
        grid.paste(bar, (c * w, r * H_per_row + h))
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", default=r"D:\hf_cache\lerobot\Twu31\so101_hand_blue_napkin")
    ap.add_argument("--out_dir", default=r"D:\soarm101\rl_iql\validate_qwen_v1")
    ap.add_argument("--episodes", default="0,25,50,75,100")
    ap.add_argument("--n_frames", type=int, default=12)
    ap.add_argument("--qwen_model", default=QWEN_MODEL_ID)
    args = ap.parse_args()

    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    info = json.loads((dataset_root / "meta" / "info.json").read_text())
    fps = info["fps"]
    ep_indices = [int(x) for x in args.episodes.split(",")]
    print(f"Qwen2.5-VL phase validation on {len(ep_indices)} episodes × {args.n_frames} frames @ {fps}fps")
    print(f"Phases: " + ", ".join(f"{L}={p:.2f}" for L, _, p in PHASES))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nLoading Qwen2.5-VL: {args.qwen_model} on {device}")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.qwen_model)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.qwen_model, torch_dtype=torch.bfloat16, device_map=device
    ).eval()
    print(f"  loaded in {time.time()-t0:.1f}s  VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB")

    letter_token_ids = get_letter_token_ids(processor)
    print(f"  letter token ids: {letter_token_ids}")
    prompt_text = build_phase_prompt()
    print(f"\n--- Prompt ---\n{prompt_text}\n---")

    print(f"\n{'Ep':>3} {'frame':>6} {'time':>6} {'A':>5} {'B':>5} {'C':>5} {'D':>5} {'E':>5} {'prog':>6}")
    print("-" * 60)

    for ep_idx in ep_indices:
        video_path = dataset_root / "videos" / "chunk-000" / CAMERA_KEY / f"episode_{ep_idx:06d}.mp4"
        if not video_path.exists():
            print(f"  [skip ep {ep_idx}] missing")
            continue

        frames, fidxs, T_total = decode_n_frames_uniform(video_path, args.n_frames)

        scores = []
        ep_t0 = time.time()
        for img_arr in frames:
            pil = Image.fromarray(img_arr)
            phase_probs, prog = score_frame_phase(
                pil, model, processor, prompt_text, letter_token_ids, device
            )
            scores.append((phase_probs, prog))
        ep_elapsed = time.time() - ep_t0

        for fi, (probs, prog) in zip(fidxs, scores):
            print(f"{ep_idx:>3} {fi:>6} {fi/fps:>5.1f}s "
                  f"{probs['A']:>5.2f} {probs['B']:>5.2f} {probs['C']:>5.2f} "
                  f"{probs['D']:>5.2f} {probs['E']:>5.2f} {prog:>6.3f}")
        print(f"   (ep_total={T_total} frames = {T_total/fps:.1f}s, {ep_elapsed:.1f}s for {len(frames)} frames "
              f"= {ep_elapsed/len(frames)*1000:.0f}ms/frame)")

        grid = make_grid(frames, scores, fidxs, fps=fps)
        out_path = out_dir / f"ep{ep_idx:03d}_grid.jpg"
        grid.save(out_path, quality=85)
        print(f"  saved {out_path}")

    print(f"\nDone. Check JPGs in {out_dir}")
    print("Score should:")
    print("  - early frames: high P(A) [idle], prog ≈ 0")
    print("  - mid frames:   high P(B/C/D), prog rising")
    print("  - late frames:  high P(E),     prog ≈ 1")


if __name__ == "__main__":
    main()
