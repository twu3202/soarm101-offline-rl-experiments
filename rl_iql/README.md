# Offline RL (IQL) on SmolVLA's 100-demo dataset — VLM-relabeled rewards

Independent of `rl/`, `rl_sac/`, and SmolVLA training code. This folder implements:

> **Offline RL pipeline**: SigLIP-Large reads the demo videos, finds the actual handoff
> moment in each episode (with a hard [10s, 20s] search window), truncates the idle tail,
> assigns differential reward per step. Output: a clean transitions buffer ready for IQL.

## Why this folder exists

- `rl_sac/` failed because it tried to train pure SAC in ManiSkill3 sim (sim2real gap +
  no demo prior + cube != napkin).
- `rl/` (Residual SAC + RLPD) needs a working base policy and online interaction in sim.
- **You can't train on real arm** during this experiment, and **sim2real is too lossy**.
- Solution: **offline RL** — use only the 100 existing demos, no sim, no real arm during
  training. IQL is the algorithm of choice.

## The reward problem (solved here)

Demos lack step-wise rewards. Options:

| Approach | Why rejected (or kept) |
|---|---|
| `r=1` at last frame only | Doesn't work: many demos record 20s but task done in ~10s; "last frame" = idle |
| Time-based progress regression | Same issue: assumes uniform progress, but tail is idle |
| Progress classifier on last 15% | Same issue: trains on idle-with-napkin frames |
| Dense shaped reward from positions | Demos lack napkin/hand 3D positions |
| **SigLIP per-frame reward + hard [10s,20s] window for success detection** | ✅ Chosen |

The hard window enforces user's domain knowledge: **success must be after 10s** (task
length) **and before 20s** (recording cap). Within that window, SigLIP picks the
peak-score frame. Outside it, idle tail is truncated.

## Files

| File | Purpose |
|---|---|
| `prompts.py` | SigLIP positive/negative text prompts (tune here, not in scripts) |
| `validate_vlm.py` | Sanity-check tool: score N frames per episode, save annotated grid JPG |
| `vlm_relabel.py` | Main pipeline: score every frame, find success, truncate, save transitions |
| `README.md` | This file |

## Quick start

```powershell
cd D:\soarm101\rl_iql
conda activate lerobot
$env:PYTHONUNBUFFERED = "1"

# Step 1: Validate prompts on 5 episodes (1-2 min)
python validate_vlm.py --episodes 0,25,50,75,100 --n_frames 12

# Eyeball JPGs in validate_v1/ — adjust prompts.py if scores look wrong, then:

# Step 2: Full relabel (5-15 min for 101 episodes on RTX 5060 Ti)
python vlm_relabel.py `
    --dataset_root D:\hf_cache\lerobot\Twu31\so101_hand_blue_napkin `
    --out_dir D:\soarm101\rl_iql\relabeled_v1
```

## Output format

`relabeled_v1/transitions.npz` keys (each is one big array, concatenated across episodes):

| Key | Shape | Dtype | What |
|---|---|---|---|
| `state` | (N, 6) | float32 | 6 joint positions at step t |
| `action` | (N, 6) | float32 | target positions at step t (in [-1, 1] normalized) |
| `reward` | (N,) | float32 | differential SigLIP progress + terminal bonus |
| `next_state` | (N, 6) | float32 | 6 joints at step t+1 |
| `done` | (N,) | bool | True only on last transition of each episode |
| `episode_id` | (N,) | int32 | which episode this came from (0-100) |
| `frame_idx` | (N,) | int32 | frame within the (truncated) episode — for re-loading image at IQL training |

**Images NOT stored** in transitions.npz. Re-load on demand from the original videos using
`episode_id` + `frame_idx`. Saves ~10GB of disk and lets IQL use any image resolution.

`relabeled_v1/episodes_meta.npz` keys (one entry per episode):

| Key | What |
|---|---|
| `episode_id` | 0-100 |
| `raw_length` | original frame count |
| `truncated_length` | after idle-tail removal |
| `success_frame` | detected success frame (in [10s, 20s] window) |
| `max_score` | SigLIP progress score at that frame |
| `status` | `ok` / `low_confidence` / `too_short` |

`relabeled_v1/scores_per_episode/episode_NNNNNN.npz` — per-frame raw scores, for debugging
and plotting.

## Reward formula

```
progress_t = (siglip_pos_sim_t - siglip_neg_sim_t + 1) / 2     # in [0, 1]
r_t = progress_{t+1} - progress_t                               # differential
r_{T-1} += 1.0                                                  # terminal bonus
```

**Why differential**: total return = progress(end) - progress(start) ≈ 1.0 regardless of
episode length. Idle frames get r=0 (progress doesn't change). Naturally penalizes the
robot for not making progress.

## Hyperparameters (in vlm_relabel.py)

| Constant | Default | Effect |
|---|---|---|
| `SIGLIP_MODEL_ID` | `google/siglip-large-patch16-384` | Bigger = better but slower |
| `CAMERA_KEY` | `observation.images.front` | `front` shows handoff; `handeye` shows gripper |
| `TAIL_BUFFER_FRAMES` | 5 | Keep 5 frames past detected success before truncating |
| `TERMINAL_BONUS` | 1.0 | Reward added on last transition |
| `SUCCESS_MIN_THRESHOLD` | 0.5 | Below this, status='low_confidence' (still saved, but flagged) |
| `VLM_BATCH_SIZE` | 16 | Frames per SigLIP forward pass — bump if you have VRAM headroom |

## Expected runtime (RTX 5060 Ti 16GB)

| Step | Time |
|---|---|
| Load SigLIP-Large | ~10 sec |
| Encode prompts (one-time) | ~1 sec |
| Per episode (~400 frames) | ~3-6 sec (decode + score) |
| **101 episodes total** | **5-12 min** |

Memory: ~3 GB VRAM (SigLIP fp16) + ~500 MB RAM per episode (decoded frames, freed
between episodes).

## Next step (after this folder works)

Train IQL on `transitions.npz`:
- Actor: 2-3 layer MLP (state → action), warm-start from SmolVLA action expert weights
- Critic: twin Q-network, no warm-start
- Value: separate V network with expectile regression (key IQL trick)
- ~500k gradient steps, batch 256, ~2-6 hours on this GPU

That trainer goes in `rl_iql/iql.py` + `rl_iql/train.py` (not written yet — confirm reward
quality first).
