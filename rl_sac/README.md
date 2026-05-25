# Pure SAC in ManiSkill3 SO-100 (Path A)

Standalone SAC training in sim, **independent** of the SmolVLA + Residual SAC code in `..\rl\`.

## Why separate from `rl/`?

The original plan was Residual SAC on top of frozen SmolVLA. But probing showed
SmolVLA → 0/10 grasps in sim (coord-system mismatch: sim is delta-position control in
[-1,1], SmolVLA was trained on absolute normalized [-100,+100]). Residual on broken
base is pointless.

This folder = **Path A**: drop SmolVLA, train SAC from scratch in sim.

## Files

| File | Purpose |
|---|---|
| `env.py` | ManiSkill3 SO-100 wrapper (copy of rl/env.py) |
| `reward.py` | Handoff reward function (copy of rl/reward.py) |
| `sac.py` | Pure SAC agent (no base_action concept, simpler than rl/residual_sac.py) |
| `buffer.py` | Simple FIFO replay buffer (no prior-demo mixing) |
| `train.py` | Training loop |

## Quick start

```powershell
cd D:\soarm101\rl_sac
conda activate lerobot
$env:PYTHONUNBUFFERED = "1"

# Short smoke test (50 ep, ~5-15 min CPU sim)
python train.py --num_episodes 50 --max_episode_steps 200 \
    --out_dir D:\soarm101\rl_sac\runs\smoke

# Real run (500 ep, several hours on CPU; minutes on GPU)
python train.py --num_episodes 500 --max_episode_steps 200 \
    --out_dir D:\soarm101\rl_sac\runs\v0
```

## Expected behavior

- Episode 1-5: warmup random actions (no SAC update, just fill buffer)
- Episode 5-50: SAC updates begin. Critic loss drops, actor loss grows in magnitude (Q rising)
- Episode 50-200: occasional grasps start appearing (RND drives exploration)
- Episode 200-500: success rate climbs, alpha decays

## Tuning knobs

| Arg | Default | Effect |
|---|---|---|
| `--rnd_weight` | 0.5 | Intrinsic exploration bonus. Lower (0.1) once successes are happening |
| `--updates_per_step` | 2 | SAC updates per env-step (1-4 range). Higher = faster learning, more compute |
| `--max_episode_steps` | 200 | Episode length cap (env default is 64 which is too short for handoff) |
| `--warmup_episodes` | 5 | Random-action episodes to fill buffer first |
| `--batch_size` | 128 | SAC minibatch size |

## Reward tuning (in reward.py)

| Coefficient | Default | When to change |
|---|---|---|
| `TASK_SUCCESS_BONUS` | 5.0 | Increase if model gets stuck at "approach but no grasp" |
| `GRASP_BONUS` | 1.0 | Increase to encourage grasp over pure-approach behavior |
| `APPROACH_REWARD_SCALE` | 1.0 | Lower if policy plateaus at "just hovering near cube" |
| `SMOOTHNESS_SCALE` | -0.02 | More negative = smoother actions, slower learning |
| `STEP_PENALTY` | -0.01 | More negative = stronger urgency, may exit episodes prematurely |

## What's needed before real-arm deployment

1. **Solve sim→real coord mismatch**: train sim policy with same control mode as real arm (`pd_joint_pos` absolute), or write a coord converter for inference
2. **Vision encoder for actor/critic**: currently state-only (6 joints). For real-world generalization need to take images
3. **Domain randomization tuning**: env.py already enables ManiSkill's built-in DR but ranges may need adjustment for real-world conditions
4. **Sim2real validation**: deploy trained policy on real arm, expect 0-50% success initially, iterate
