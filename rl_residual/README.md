# Residual IQL on SmolVLA v2

Separate from `rl_iql/` (state-only IQL) and `rl/` (sim-based residual SAC).
This folder: **offline residual IQL** using SmolVLA v2 as the frozen base policy.

## Why this folder

Plain Vision-IQL (in `rl_iql/`) used only frozen SigLIP features and did not
leverage SmolVLA's task-specific training (action expert was trained 160k steps
to get 70% real-arm success). This folder fixes that:

```
total_action(s) = clip(SmolVLA(s) + RESIDUAL_FRACTION × residual_policy(s), action_min, action_max)
                  ↑ frozen, 70% prior                ↑ small correction, learned by IQL
```

The residual policy is a small MLP trained with IQL machinery:
- **Actor input**: state + base_action (so it knows what SmolVLA suggested)
- **Actor output**: residual ∈ [-1, 1] (tanh-squashed)
- **Critic**: Q(state, total_action) — same TD machinery
- **AWR loss**: weight residual log-probability by advantage

## Constraints respected
- ❌ **Do not modify** SmolVLA code (we only call it via LeRobot API)
- ❌ **Do not modify** SmolVLA v2 weights (frozen, read-only)
- ✅ All new code lives in `D:\soarm101\rl_residual\`
- ✅ All artifacts saved to D: drive

## Files

| File | Purpose |
|---|---|
| `extract_smolvla_actions.py` | Run SmolVLA v2 at every demo frame → `base_actions.npz` |
| `augment_transitions_with_base.py` | Merge v3 transitions + base_actions → `transitions_residual.npz` |
| `residual_iql.py` | `ResidualIQLAgent` class (subclass of IQL machinery from `rl_iql/iql.py`) |
| `train_residual_iql.py` | Training loop with same hold-out as `rl_iql/` for fair comparison |
| `README.md` | This file |

## Pipeline

```powershell
cd D:\soarm101\rl_residual
conda activate lerobot
$env:PYTHONUNBUFFERED = "1"

# Step 1: Extract SmolVLA's per-frame base actions (~30 min on RTX 5060 Ti)
python extract_smolvla_actions.py

# Step 2: Build residual training dataset (seconds)
python augment_transitions_with_base.py

# Step 3: Train residual IQL (~60-90 min)
python train_residual_iql.py --num_steps 500000 --residual_fraction 0.2
```

## Output format

`transitions_residual.npz` schema:

| Key | Shape | Notes |
|---|---|---|
| state | (N, 6) | qpos |
| action | (N, 6) | demo action (target) |
| base_action | (N, 6) | SmolVLA's suggestion at frame t |
| base_action_next | (N, 6) | SmolVLA's suggestion at frame t+1 |
| reward | (N,) | v3 gripper-event reward |
| next_state | (N, 6) | |
| done | (N,) | |
| episode_id, frame_idx | (N,) | for lookup / debugging |

## Key hyperparameter

`--residual_fraction` controls how much the residual can move the action:

| Value | Effect |
|---|---|
| 0.1 | Residual can shift up to ±10% of action range. Very tight; base mostly determines. |
| **0.2** (default) | ±20%. Moderate correction. Recommended starting point. |
| 0.5 | ±50%. Aggressive correction. Risk: residual dominates, "warm start" benefit fades. |
| 1.0 | ±100%. Equivalent to full IQL (residual = full action - base) — no constraint. |

Lower is safer (closer to SmolVLA's 70% behavior); higher gives more room to learn but also more room to over-fit.

## Evaluation metric

The training script reports two MSEs:
- **`total_action_mse`**: error of (base + residual_iql) on holdout
- **`smolvla_base_mse`**: error of SmolVLA alone on holdout (no residual)

The interesting number is `(base - total) / base × 100%` = improvement over SmolVLA.

If this is positive, residual IQL is making SmolVLA better on holdout.
If negative, residual IQL is hurting — should reduce `residual_fraction` or stop.

## Comparison anchor

```
SmolVLA v2 baseline (real arm):   70% success rate
SmolVLA v2 baseline (offline MSE): will be reported by `eval_mse_base`
Residual-IQL target:              improve MSE by 5-20% over base
```

## Caveat: still limited by demo data

This residual approach **cannot exceed the demo dataset's information ceiling**.
If demos don't show how to handle a particular hand position, neither SmolVLA nor
residual-IQL will know. The improvement we can hope for is "make SmolVLA fix its
own systematic errors by leveraging the Q learned from rewards" — which is
fundamentally bounded.

For larger improvements: collect more demos or do real-arm HIL-SERL.
