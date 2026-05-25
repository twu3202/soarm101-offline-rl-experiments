# Residual SAC + RLPD for SO-ARM101 (skeleton)

Implements **Residual RL on top of frozen SmolVLA** with:
- ManiSkill3 SO-100 handoff env
- Domain randomization (DR)
- 4-component reward (task / smoothness / BC reg / RND intrinsic)
- RLPD-style replay buffer (50% prior demos + 50% online)
- SAC with twin critic + entropy regularization
- RND (Random Network Distillation) for exploration

## Architecture

```
            ┌─────────────────────────────────┐
            │   FROZEN SmolVLA (450M params)  │ ← deployed unchanged on real arm
            │   takes obs → a_base ∈ [-1,1]   │
            └────────────┬────────────────────┘
                         │
                ┌────────▼─────────────────────────┐
                │   RESIDUAL POLICY (small MLP)    │ ← trained in sim
                │   state → Δa ∈ [-0.2, +0.2]      │
                └────────┬─────────────────────────┘
                         │
                  a_final = clip(a_base + Δa, -1, 1)
                         │
                         ▼
                ┌──────────────────────────────────┐
                │   SO-100 sim env (ManiSkill3)    │
                │   reward = task + smooth + RND   │
                └──────────────────────────────────┘
                         │
                         ▼
                   reward → buffer → SAC update
```

## Files

| File | Purpose |
|---|---|
| `env.py` | ManiSkill3 SO-100 wrapper with handoff task + DR |
| `reward.py` | Reward function (R_task + R_smoothness + diagnostics) |
| `residual_sac.py` | Residual actor + twin critic + RND module + agent |
| `rlpd_buffer.py` | RLPD replay buffer + LeRobot demo loader |
| `train.py` | Main training loop |

## Prerequisites

```powershell
conda activate lerobot
# Already installed: mani_skill 3.0.1, sapien 3.0.3, torch (GPU or CPU)
# Verify:
python -c "import mani_skill, sapien, torch; print('OK')"
```

## Quick start

### 1. Smoke test the env (~30 sec)

```powershell
cd D:\soarm101\rl
python env.py
```

Should print state/image shapes + a few step results.

### 2. Launch full training (~hours, CPU sim)

```powershell
python train.py `
    --smolvla_path "D:\soarm101\outputs\smolvla_napkin_v2\checkpoints\160000\pretrained_model" `
    --demo_repo_id "Twu31/so101_hand_blue_napkin" `
    --num_episodes 500 `
    --updates_per_step 2 `
    --out_dir "D:\soarm101\rl\runs\v0"
```

Progress logs every 100 SAC updates. Checkpoints every 50 episodes.

## Hyperparameters to tune (in priority order)

| Param | File | Default | Effect |
|---|---|---|---|
| `RESIDUAL_SCALE` | `residual_sac.py` | 0.2 | How far residual can deviate from base (0.1 conservative, 0.5 aggressive) |
| `rnd_weight` | `residual_sac.py` `ResidualSACAgent.__init__` | 0.5 | Exploration bonus weight (anneal to 0.1 later) |
| `bc_weight` | `residual_sac.py` | 0.1 | Penalize residual magnitude (keep close to SmolVLA) |
| `SMOOTHNESS_SCALE` | `reward.py` | -0.02 | Anti-jerk strength |
| `TASK_SUCCESS_BONUS` | `reward.py` | 5.0 | One-shot handoff reward |
| `LIFT_THRESHOLD_M` | `reward.py` | 0.10 | How high cube must be lifted to count |
| `--updates_per_step` | `train.py` | 2 | SAC updates per env step (higher = faster but unstable) |
| `--warmup_episodes` | `train.py` | 10 | Pure-SmolVLA episodes before residual kicks in |

## What's a stub vs. complete

| Component | State | Notes |
|---|---|---|
| Env wrapper | **Skeleton** | DR hooks are placeholders; needs proper actor handle from ManiSkill SO100 env |
| Reward function | **Working** | But `cube_pose`/`tcp_pose` extraction depends on env exposing these in info — VERIFY |
| Residual actor / critic | **Complete** | Standard SAC, runs out of box |
| RND module | **Complete** | Standard implementation |
| RLPD buffer | **Complete** | Both prior + online + 50/50 sampling |
| Training loop | **Complete** | But needs verification on real env |
| Image input to residual | **Stub** | Currently state-only. For vision-aware corrections, add CNN encoder |
| Sim2real deployment | **Not implemented** | After training, need an inference script that loads residual + SmolVLA + drives real arm |

## Known issues / TODOs

1. **`reward.py` cube_pose extraction**: depends on ManiSkill SO100GraspCube exposing pose in info dict. May need to access `env.unwrapped.cube.pose` directly.
2. **DR hooks in `env.py`**: empty placeholders. Need to look at SO100GraspCube source to find the actual cube/scene handles.
3. **Image observations not used by residual policy**: currently state-only. For vision-dependent corrections (which the user actually needs based on real arm failure modes), add a frozen CNN encoder taking image features → state vector.
4. **No CUDA Toolkit on Windows**: sim runs on CPU backend. Training will be slow (~5-10 episodes/min). On Linux with CUDA, ManiSkill3 GPU sim allows 1000+ parallel envs.
5. **No reward classifier**: real-arm deployment would benefit from a learned reward classifier (success/fail predictor). Train from accumulated eval episodes.
6. **No sim2real deployment script**: after training, need a real-arm inference loop that:
   - Loads frozen SmolVLA + trained residual
   - Reads real arm state
   - Computes `a = SmolVLA(obs) + tanh(residual(state)) * 0.2`
   - Sends to follower at 30 Hz

## Estimated effort to make production-ready

| Step | Time |
|---|---|
| Verify env reward + DR hooks | 1 day |
| Add vision encoder for residual | 1 day |
| Tune hyperparameters (5-10 sim training runs) | 3-5 days |
| Build reward classifier | 2 days |
| Sim2real deployment script | 1 day |
| Real-arm validation + iteration | 3-5 days |
| **Total** | **~2-3 weeks** |

## References

- [Residual Policy Learning (Silver et al. 2018)](https://arxiv.org/abs/1812.06298)
- [RLPD (Ball et al. 2023)](https://arxiv.org/abs/2302.02948)
- [SAC (Haarnoja et al. 2018)](https://arxiv.org/abs/1801.01290)
- [RND (Burda et al. 2018)](https://arxiv.org/abs/1810.12894)
- [ManiSkill3 docs](https://maniskill.readthedocs.io/)
- [LeRobot SAC implementation](https://github.com/huggingface/lerobot/tree/main/src/lerobot/policies/sac)
