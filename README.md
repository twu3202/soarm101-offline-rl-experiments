# SO-ARM101 Offline RL Experiments — A Negative Result

> **TL;DR**: We tried to improve a working SmolVLA imitation-learning policy (80%+ real-arm
> success on "Hand me the blue napkin") using **offline RL on its 100+ demos** — five different
> approaches, all failed. The best one — Residual IQL on top of SmolVLA — looked like a 51%
> improvement by offline MSE but collapsed to **0% real-arm success** due to closed-loop
> distribution-shift cascade. This repo documents the journey so others don't make the same
> bets.

## Why publish a negative result?

Because the offline-RL-on-IL-policy pattern is **superficially appealing and trap-laden**:

- Offline MSE on hold-out demos looks great (we hit 51% reduction)
- But MSE is open-loop, real deployment is closed-loop, and the gap is fatal
- This isn't a bug — it's a fundamental limitation of offline RL without environment interaction

If you're considering "use my demos to bootstrap offline RL," read the
[lessons](#-the-big-lessons) section first.

## Hardware / Task context

- **Robot**: SO-ARM101 (6-DOF, STS3215 servos, ~$300 build)
- **Task**: "Hand me the blue napkin" (handoff a tissue pack from table to human hand)
- **Production policy**: SmolVLA v2 (SmolVLM-2-500M backbone + flow-matching action expert),
  trained on 101 demos × 13.4s @ 30fps, 160k steps. Achieves **80%+ real-arm success**.
  Published: [`Twu31/smolvla-so101-blue-napkin-160k`](https://huggingface.co/Twu31/smolvla-so101-blue-napkin-160k)
  (earlier checkpoint: [`-50k`](https://huggingface.co/Twu31/smolvla-so101-blue-napkin-50k))
- **Dataset**: [`Twu31/so101_hand_blue_napkin`](https://huggingface.co/datasets/Twu31/so101_hand_blue_napkin)
  — 101 demonstrations recorded via teleoperation, 6D joint state + 2 RGB cameras (front + wrist)
- **Real-arm eval rollouts**: [`Twu31/so101_hand_blue_napkin_eval_rollouts`](https://huggingface.co/datasets/Twu31/so101_hand_blue_napkin_eval_rollouts)

The question we tried to answer: **can offline RL on these 101 demos push success rate higher
than what pure IL achieved?**

## Approaches tried

| # | Folder | Approach | Offline MSE | Real-arm |
|---|---|---|---|---|
| 1 | `rl_iql/` | SigLIP reward labeling → IQL | — | failed at labeling stage (top-down view OOD for SigLIP) |
| 2 | `rl_iql/` | Qwen2.5-VL-3B reward labeling → IQL | — | failed at labeling (11s/frame + same OOD problem) |
| 3 | `rl_iql/` | State-distance reward → IQL v1 | 0.00686 | — (≡ BC v1, AWR degenerated) |
| 4 | `rl_iql/` | BC baseline v1 | 0.00680 | — |
| 5 | `rl_iql/` | Gripper-event reward → IQL v3 | 0.00700 | — (slightly worse than smooth reward) |
| 6 | `rl_iql/` | Vision-IQL (pre-extracted SigLIP features) | 0.00911 | — (overfit) |
| 7 | `rl_iql/` | Regularized Vision-IQL | 0.01531 | — (underfit) |
| 8 | `rl_residual/` | **Residual IQL f=0.5 on SmolVLA** | **0.00389** ⭐ | **0% (cascade)** ❌ |
| 9 | `rl_residual/` | Residual IQL f=0.1 (tightest) | 0.00526 | low (partial cascade) |
| — | (baseline) | **SmolVLA v2 alone** | 0.00873 | **80%+** ✅ |

## ⭐ The big lessons

### 1. Offline MSE does not predict real-arm success
Residual IQL improved offline MSE by 51% over SmolVLA alone. The same residual policy
deployed on the real arm got **0%** while SmolVLA alone gets **80%+**.

### 2. Closed-loop distribution shift cascade
- **Offline (open-loop)**: at each frame we feed the policy the *demo's actual state*, so errors don't compound. Small residuals look fine.
- **Real arm (closed-loop)**: at each frame the policy receives a state that's the *result of the previous action*. A small residual nudges the arm slightly off the demo trajectory → next residual prediction is computed on a state the network never saw → drift compounds → catastrophic failure.

This is invisible to offline metrics. **The only honest evaluation for closed-loop tasks is
closed-loop evaluation** (sim or real arm).

### 3. SmolVLA's chunk-based self-correction works *because* it ignores per-step residuals
SmolVLA queries fresh every 50 frames and overwrites whatever drift accumulated. Adding a
per-frame residual *breaks this property* — that's how a "small improvement" became 0%.

### 4. State-only IQL degenerates to BC on multi-modal demo data
Same state can correspond to different "correct" actions across episodes (because the human-hand
position varies). Q learns nothing distinguishing → advantage ≈ 0 → AWR weights ≈ 1.0 → actor
loss reduces to negative-log-likelihood ≡ BC. Verified empirically: IQL v1 and BC v1 produce
nearly identical MSE.

### 5. Pre-extracted vision features (frozen SigLIP mean-pool) overfit catastrophically
6D state → 1926D state augmented with SmolVLA's frozen SigLIP features blew first-layer params
from 33k to 493k while training data stayed at 32k transitions. Result: σ collapsed to 0.009
(over-confident), per-step jitter 5× the demo jitter (chunk-edge oscillation), holdout MSE
*worse* than state-only.

### 6. Sparse "smart" reward (gripper events) didn't help IQL
We detected the 4-event structure (open1 → close1 → open2 → success) cleanly via scipy peak
detection (101/101 episodes), but the resulting sparse rewards just caused worse overfitting
around spike neighborhoods, not the hoped-for AWR de-degeneration.

## Reproducing

```powershell
conda create -n lerobot python=3.10
conda activate lerobot
# Install LeRobot from your local vendored fork (with Windows patches for SmolVLA)
pip install -e <lerobot path>
pip install pyarrow av scipy sentencepiece

# Download dataset
huggingface-cli download Twu31/so101_hand_blue_napkin --repo-type dataset
```

### Phase 1 — state-only IQL pipeline
```powershell
cd rl_iql

# Detect success frame from joint velocity, compute reward, save transitions
python state_relabel.py            # state-distance reward (v1)
python state_relabel_v3.py         # 4-event gripper reward (v3)

# Train
python train_iql.py --transitions relabeled_state_v1/transitions.npz --num_steps 500000
python train_bc.py  --transitions relabeled_state_v1/transitions.npz --num_steps 500000

# Evaluate with NLL + jitter (better than raw MSE for multi-modal demos)
python compute_nll.py
python plot_diagnostics.py
```

### Phase 2 — Residual IQL on SmolVLA
```powershell
cd ../rl_residual

# One-time: query SmolVLA for base actions at every frame (chunk mode, ~10 min)
python extract_smolvla_actions.py

# Combine
python augment_transitions_with_base.py

# Train (sweep over residual_fraction)
python train_residual_iql.py --residual_fraction 0.1 --out_dir runs/residual_iql_f01
python train_residual_iql.py --residual_fraction 0.5 --out_dir runs/residual_iql_f05

# Real-arm A/B test (requires SO-ARM101 connected)
.\eval_real_arm.ps1 -Mode both -NumEpisodes 5
```

## Folder layout

```
rl_iql/                     State-only IQL + BC baseline + Vision-IQL variants
├── iql.py                  IQLAgent class (GaussianActor + TwinQ + ValueNet + AWR)
├── train_iql.py            Training loop with holdout action-MSE eval
├── train_bc.py             BC baseline (same actor arch, MLE loss)
├── state_relabel*.py       3 reward-labeling variants (state-distance / 2-event / 4-event)
├── vlm_relabel*.py         VLM reward labeling attempts (SigLIP + Qwen) — both failed
├── extract_smolvla_features.py  Vision-IQL feature pre-extraction (overfit)
├── compute_nll.py          NLL + jitter eval (more honest than MSE)
├── plot_diagnostics.py     Training curves + success-frame distribution
├── plots/                  All diagnostic PNGs
└── runs/                   Training ckpts (excluded from git; see .gitignore)

rl_residual/                Residual IQL on top of frozen SmolVLA
├── residual_iql.py         ResidualIQLAgent (actor outputs residual on base action)
├── train_residual_iql.py   Training loop + holdout eval vs SmolVLA-base
├── extract_smolvla_actions.py   Cache SmolVLA's per-frame base actions (chunk mode)
├── augment_transitions_with_base.py
├── compute_nll_residual.py
├── plot_5way.py            Final comparison plot vs all baselines
├── plot_fraction_sweep.py  0.1/0.2/0.3/0.5 residual_fraction comparison
├── eval_residual_iql.py    REAL-ARM inference (where we discovered 0% failure)
└── eval_real_arm.ps1       PowerShell wrapper for the above

rl_sac/                     Earlier abandoned attempt: pure SAC in ManiSkill3 sim
rl/                         Earlier abandoned attempt: Residual SAC + RLPD in sim
```

## What might actually work (didn't try)

1. **DAgger**: deploy the residual on real arm → record the drift trajectories → add them to
   the training set → re-train. Closes the closed-loop gap by exposing the network to its own
   drift states.
2. **HIL-SERL**: real-arm RL with human-takeover. LeRobot has native support.
3. **Action smoothing at inference**: low-pass filter the residuals across time. Cheap to try
   (5-line code change) and might suppress the cascade.
4. **More demos**: 500+ vs current 101. Pure IL with more data probably beats any offline RL.
5. **Closed-loop sim fine-tuning**: build a sim that matches the real arm well enough to do
   in-loop RL fine-tuning of SmolVLA.

## What happened next

A follow-up project — **[twu3202/soarm101-vla](https://github.com/twu3202/soarm101-vla)** — took the
lessons above to a harder task (multi-cube sorting) with a bigger VLA (π0.5 + LoRA) and a much
smaller demo budget (10 demos). Two of the "didn't try" items above got tested there:

- **Action smoothing at inference (#3)** — real: an EMA on the arm joints (gripper left crisp)
  visibly reduced jitter and was part of the best-performing config.
- **More demos (#4)** — confirmed from the other direction: **10 demos got ~20% real-arm success**
  at best, versus 80%+ from the 101 demos here. Demo count, not algorithm cleverness, was the
  binding constraint.

It also reproduced the core lesson of this repo in a new form: the checkpoint with the **lowest
offline error generalised worst** on the real arm — it had become measurably less sensitive to its
cameras, and failed completely, while a less-converged checkpoint worked. Same trap, new disguise.

## Acknowledgements

- LeRobot — SmolVLA, dataset format, real-arm interface
- Hugging Face — SigLIP, Qwen2.5-VL hosting
- IQL paper (Kostrikov et al. 2022) — the algorithm we kept failing to beat BC with
- Q-Chunking (Park & Levine 2024) — pointed us at chunk-based RL we ultimately didn't implement

## License

MIT. Code is in messy research-quality state; PRs welcome to clean up.
