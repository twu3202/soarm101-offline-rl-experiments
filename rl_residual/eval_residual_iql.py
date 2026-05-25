"""Real-arm inference for Residual IQL on SO-ARM101.

Two modes for A/B testing:
  --mode smolvla_only   : just SmolVLA chunks (baseline = current production 70%)
  --mode residual_iql   : SmolVLA base + Residual IQL correction (our final method)

Both modes use the EXACT same observation pipeline (state + 2 cameras) and the
EXACT same SmolVLA query schedule (every chunk_size=50 frames). The only
difference is whether the residual policy adds its small correction on top.

Per episode:
  - Records MP4 of front camera
  - Saves (state, action, base_action, residual) trajectory to .npz
  - Prompts user for success/failure
  - Writes summary JSON at end

Usage:
    cd D:\\soarm101\\rl_residual
    # Baseline (SmolVLA alone)
    python eval_residual_iql.py --mode smolvla_only --num_episodes 5

    # Residual IQL (our method)
    python eval_residual_iql.py --mode residual_iql \\
        --residual_ckpt D:\\soarm101\\rl_residual\\runs\\residual_iql_f05\\residual_iql_final.pt \\
        --num_episodes 5

    # Most common: run both back-to-back for direct comparison
    python eval_residual_iql.py --mode both --num_episodes 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# === Windows CUDA workaround (same as env.py) ===
if os.path.exists(r"D:\soarm101\cuda_workaround"):
    os.add_dll_directory(r"D:\soarm101\cuda_workaround")
_cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin"
if os.path.exists(_cuda_bin):
    os.add_dll_directory(_cuda_bin)

import numpy as np
import torch

# Reuse Residual IQL code
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "rl_iql"))
from iql import GaussianActor  # noqa: E402
from residual_iql import ResidualNormalizer  # noqa: E402


# Joint order must match dataset (see info.json features.action.names)
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex",
               "wrist_flex", "wrist_roll", "gripper"]
TASK_TEXT = "Hand me the blue napkin"


def make_robot(follower_port: str, follower_id: str,
                handeye_index: int, front_index: int, fps: int):
    """Build SO-ARM101 follower with two OpenCV cameras."""
    from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
    from lerobot.cameras.opencv import OpenCVCameraConfig

    cameras = {
        "handeye": OpenCVCameraConfig(index_or_path=handeye_index, width=640, height=480, fps=fps),
        "front": OpenCVCameraConfig(index_or_path=front_index, width=640, height=480, fps=fps),
    }
    cfg = SO101FollowerConfig(port=follower_port, id=follower_id, cameras=cameras)
    robot = SO101Follower(cfg)
    return robot


def obs_to_state_image(obs: dict, device: str):
    """Convert robot observation dict → (state_tensor, img_front, img_handeye).
    state_tensor: (1, 6) float32 in raw joint units, ordered to match dataset.
    img_*:        (1, 3, H, W) float in [0, 1].
    """
    state_np = np.array([obs[f"{m}.pos"] for m in JOINT_NAMES], dtype=np.float32)
    state_t = torch.as_tensor(state_np, device=device).unsqueeze(0)

    def to_img(rgb):
        # rgb is (H, W, 3) uint8 from OpenCV
        return torch.as_tensor(rgb, device=device).permute(2, 0, 1).unsqueeze(0).float() / 255.0

    img_front = to_img(obs["front"])
    img_handeye = to_img(obs["handeye"])
    return state_t, state_np, img_front, img_handeye


def action_dict_from_array(action_arr: np.ndarray) -> dict:
    """Convert (6,) array → {motor.pos: val} dict expected by send_action."""
    return {f"{m}.pos": float(action_arr[i]) for i, m in enumerate(JOINT_NAMES)}


class ResidualController:
    """Chunked SmolVLA + per-frame residual correction.

    Holds a cached SmolVLA action chunk (length = chunk_size). The chunk gets
    refreshed every `chunk_size` calls. Residual policy queries every call.
    """

    def __init__(self, smolvla_policy, residual_actor, residual_normalizer,
                 residual_fraction: float, use_residual: bool,
                 task_text: str, device: str):
        self.smolvla = smolvla_policy
        self.residual_actor = residual_actor
        self.normalizer = residual_normalizer
        self.residual_fraction = residual_fraction
        self.use_residual = use_residual
        self.task_text = task_text
        self.device = device
        self.chunk_size = smolvla_policy.config.n_action_steps  # 50
        self._chunk_cache = None      # (50, 6) np.float32, in RAW joint units
        self._chunk_pos = 0           # next index to consume

    def reset(self):
        """Clear chunk cache. Forces re-query of SmolVLA on next call."""
        self.smolvla.reset()
        self._chunk_cache = None
        self._chunk_pos = 0

    @torch.no_grad()
    def _query_smolvla_chunk(self, state_t: torch.Tensor,
                              img_front: torch.Tensor, img_handeye: torch.Tensor):
        """Run SmolVLA forward, return (50, 6) raw-action chunk."""
        # Reset SmolVLA's internal queue (we manage our own caching)
        self.smolvla.reset()
        batch = {
            "observation.state": state_t,
            "observation.images.front": img_front,
            "observation.images.handeye": img_handeye,
            "task": [self.task_text],
        }
        chunk = self.smolvla.predict_action_chunk(batch)  # (1, 50, 6)
        return chunk[0, :, :6].cpu().numpy()              # (50, 6)

    @torch.no_grad()
    def _query_residual(self, state_t: torch.Tensor, base_action_raw: np.ndarray) -> np.ndarray:
        """Compute residual correction. Returns (6,) raw correction (already scaled)."""
        base_t = torch.as_tensor(base_action_raw, device=self.device, dtype=torch.float32).unsqueeze(0)
        s_norm = self.normalizer.norm_state(state_t)
        base_norm = self.normalizer.norm_action(base_t)
        actor_in = torch.cat([s_norm, base_norm], dim=-1)
        residual_norm = self.residual_actor.sample(actor_in, deterministic=True)  # in [-1, 1]
        total_raw = self.normalizer.combine(base_t, residual_norm, self.residual_fraction)
        return total_raw.squeeze(0).cpu().numpy()  # (6,) raw

    def step(self, state_t, state_np, img_front, img_handeye):
        """Produce one action (6,) for the current observation.

        Returns: (action_raw, base_action_raw, residual_raw_total, did_query)
        """
        # Refresh chunk if exhausted
        did_query = False
        if self._chunk_cache is None or self._chunk_pos >= self.chunk_size:
            self._chunk_cache = self._query_smolvla_chunk(state_t, img_front, img_handeye)
            self._chunk_pos = 0
            did_query = True

        base_action = self._chunk_cache[self._chunk_pos]  # (6,)
        self._chunk_pos += 1

        if self.use_residual:
            total = self._query_residual(state_t, base_action)
        else:
            total = base_action.copy()

        return total, base_action, total - base_action, did_query


def run_episode(controller: ResidualController, robot, fps: int, max_steps: int,
                video_path: Path, log_path: Path) -> dict:
    """Run one episode. Records video + per-step state/action log.

    Returns dict with stats: {n_steps, mean_residual_l2, smolvla_queries, ...}
    """
    import imageio
    writer = imageio.get_writer(str(video_path), fps=fps, codec="libx264", quality=8)

    controller.reset()
    period = 1.0 / fps

    log = {"state": [], "action": [], "base_action": [], "residual": [],
           "timestamps": []}
    n_queries = 0
    start = time.perf_counter()
    next_tick = start

    for t in range(max_steps):
        # Pace at fixed fps
        now = time.perf_counter()
        if now < next_tick:
            time.sleep(next_tick - now)
        next_tick += period

        obs = robot.get_observation()
        state_t, state_np, img_front, img_handeye = obs_to_state_image(obs, controller.device)

        action_raw, base_raw, resid_raw, did_query = controller.step(
            state_t, state_np, img_front, img_handeye
        )
        n_queries += int(did_query)

        # Send to robot
        robot.send_action(action_dict_from_array(action_raw))

        # Record video frame (front camera, uint8)
        frame = obs["front"]
        if frame.dtype != np.uint8:
            frame = (frame * 255).clip(0, 255).astype(np.uint8)
        writer.append_data(frame)

        log["state"].append(state_np)
        log["action"].append(action_raw)
        log["base_action"].append(base_raw)
        log["residual"].append(resid_raw)
        log["timestamps"].append(now - start)

    writer.close()
    np.savez(log_path,
             state=np.stack(log["state"]),
             action=np.stack(log["action"]),
             base_action=np.stack(log["base_action"]),
             residual=np.stack(log["residual"]),
             timestamps=np.array(log["timestamps"]))

    resid_l2 = np.linalg.norm(np.stack(log["residual"]), axis=1)
    return {
        "n_steps": len(log["state"]),
        "duration_s": time.perf_counter() - start,
        "smolvla_queries": n_queries,
        "mean_residual_l2": float(resid_l2.mean()),
        "max_residual_l2": float(resid_l2.max()),
    }


def load_residual_actor(ckpt_path: str, device: str):
    """Load Residual IQL actor + normalizer from ckpt."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    n = ckpt["normalizer"]
    normalizer = ResidualNormalizer(n["state_mean"], n["state_std"],
                                     n["action_min"], n["action_max"], device=device)
    state_dim = len(n["state_mean"])
    action_dim = len(n["action_min"])
    hidden_dim = args.get("hidden_dim", 256)
    n_hidden = args.get("n_hidden", 2)
    dropout = args.get("dropout", 0.0)
    actor = GaussianActor(state_dim + action_dim, action_dim,
                          hidden_dim=hidden_dim, n_hidden=n_hidden,
                          dropout=dropout).to(device).eval()
    actor.load_state_dict(ckpt["agent"]["actor"])
    return actor, normalizer, args["residual_fraction"], int(ckpt["step"])


def run_mode(mode: str, args, smolvla_policy, out_root: Path, device: str):
    """Run all episodes for one mode (smolvla_only or residual_iql)."""
    print(f"\n{'='*60}\n=== MODE: {mode} ===\n{'='*60}")

    if mode == "residual_iql":
        if not args.residual_ckpt:
            raise ValueError("--residual_ckpt required for residual_iql mode")
        actor, normalizer, frac, step = load_residual_actor(args.residual_ckpt, device)
        print(f"Loaded Residual IQL ckpt: step {step}, fraction {frac}")
        controller = ResidualController(
            smolvla_policy, actor, normalizer, frac,
            use_residual=True, task_text=args.task, device=device,
        )
    else:
        controller = ResidualController(
            smolvla_policy, None, None, 0.0,
            use_residual=False, task_text=args.task, device=device,
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_dir = out_root / f"{timestamp}_{mode}"
    mode_dir.mkdir(parents=True, exist_ok=True)

    # === Build + connect robot ===
    robot = make_robot(args.follower_port, args.follower_id,
                       args.handeye_index, args.front_index, args.fps)
    print(f"Connecting to robot on {args.follower_port}...")
    robot.connect(calibrate=False)
    print(f"Robot connected.")

    episode_results = []
    try:
        for ep in range(args.num_episodes):
            video_path = mode_dir / f"ep{ep:02d}.mp4"
            log_path = mode_dir / f"ep{ep:02d}.npz"
            print(f"\n[Ep {ep+1}/{args.num_episodes}] Reset arm to start position, then press ENTER...")
            input()
            print(f"  Recording {args.episode_time_s}s @ {args.fps}fps...")
            stats = run_episode(controller, robot, args.fps,
                                max_steps=int(args.episode_time_s * args.fps),
                                video_path=video_path, log_path=log_path)
            print(f"  Done: steps={stats['n_steps']} ({stats['duration_s']:.1f}s)  "
                  f"smolvla_queries={stats['smolvla_queries']}  "
                  f"mean|residual|={stats['mean_residual_l2']:.2f}°  "
                  f"max|residual|={stats['max_residual_l2']:.2f}°")
            # Manual success rating
            while True:
                rating = input("  Success? [y/n/s=skip/q=quit]: ").strip().lower()
                if rating in {"y", "n", "s", "q"}:
                    break
            stats["episode"] = ep
            stats["video"] = str(video_path.name)
            stats["log"] = str(log_path.name)
            stats["success"] = (rating == "y")
            stats["skipped"] = (rating == "s")
            episode_results.append(stats)
            if rating == "q":
                print("  Quitting early.")
                break

            if ep < args.num_episodes - 1:
                print(f"  Next episode in {args.reset_time_s}s — reset scene + arm...")
                time.sleep(args.reset_time_s)
    finally:
        robot.disconnect()

    # === Summary ===
    real = [e for e in episode_results if not e.get("skipped")]
    n_succ = sum(1 for e in real if e["success"])
    summary = {
        "mode": mode,
        "n_episodes": len(real),
        "n_success": n_succ,
        "success_rate": n_succ / max(len(real), 1),
        "task": args.task,
        "fps": args.fps,
        "episodes": episode_results,
    }
    if mode == "residual_iql":
        summary["residual_ckpt"] = args.residual_ckpt
        summary["residual_fraction"] = frac
    summary_path = mode_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== {mode} summary ===")
    print(f"  Success: {n_succ}/{len(real)} = {summary['success_rate']:.0%}")
    print(f"  Saved: {summary_path}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="residual_iql",
                    choices=["smolvla_only", "residual_iql", "both"])
    ap.add_argument("--smolvla_ckpt",
                    default=r"D:\soarm101\outputs\smolvla_napkin_v2\checkpoints\160000\pretrained_model")
    ap.add_argument("--residual_ckpt",
                    default=r"D:\soarm101\rl_residual\runs\residual_iql_f05\residual_iql_final.pt")
    ap.add_argument("--out_dir", default=r"D:\soarm101\rl_residual\real_arm_eval")
    ap.add_argument("--task", default=TASK_TEXT)
    ap.add_argument("--num_episodes", type=int, default=5)
    ap.add_argument("--episode_time_s", type=int, default=20)
    ap.add_argument("--reset_time_s", type=int, default=10)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--follower_port", default="COM4")
    ap.add_argument("--follower_id", default="my_awesome_follower_arm")
    ap.add_argument("--handeye_index", type=int, default=1)
    ap.add_argument("--front_index", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # === Load SmolVLA once (both modes share it) ===
    print(f"Loading SmolVLA v2: {args.smolvla_ckpt}")
    t0 = time.time()
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    smolvla = SmolVLAPolicy.from_pretrained(args.smolvla_ckpt)
    smolvla.eval().to(device)
    print(f"  loaded in {time.time()-t0:.1f}s  VRAM: {torch.cuda.memory_allocated()/1e9:.2f}GB")

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    summaries = []
    if args.mode in {"smolvla_only", "both"}:
        summaries.append(run_mode("smolvla_only", args, smolvla, out_root, device))
    if args.mode in {"residual_iql", "both"}:
        summaries.append(run_mode("residual_iql", args, smolvla, out_root, device))

    # === Final A/B summary if mode=both ===
    if args.mode == "both":
        print(f"\n{'='*60}\n=== A/B COMPARISON ===\n{'='*60}")
        for s in summaries:
            print(f"  {s['mode']:<18}: {s['n_success']:>2}/{s['n_episodes']:<2} = {s['success_rate']:.0%}")
        a_b_path = out_root / f"ab_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(a_b_path, "w") as f:
            json.dump(summaries, f, indent=2)
        print(f"  Saved A/B summary: {a_b_path}")


if __name__ == "__main__":
    main()
