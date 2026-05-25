"""Qwen2.5-VL prompts for SO-ARM101 handoff reward labeling.

Design: 5-phase classification with logit-based soft scoring.

Why phase classification (vs yes/no):
- yes/no = binary signal, loses info on intermediate progress
- phase = continuous reward via expected value over phases
- single forward pass per frame (no autoregressive generation needed)

The object: a small blue rectangular **tissue pack** (便携纸巾小包) — packaged tissues,
hard rectangular box, sits on the table. NOT a loose napkin/cloth.

Camera: top-down view (overhead), so the robot arm appears as a vertical white shape
with the gripper at the bottom; the human hand enters from one edge.
"""

# Task description for system context. Reused in every prompt.
TASK_DESCRIPTION = (
    "A robot arm task viewed from a top-down overhead camera. "
    "A small blue rectangular tissue pack sits on a table. "
    "The robot must grasp the tissue pack and hand it to a human hand "
    "that enters the workspace."
)

# Phase definitions — must be 5 ordered phases [0, 1] progress.
# Index 0 = task not started, Index 4 = task complete.
# These letter labels are what the model picks (A/B/C/D/E), then we map to [0, 1].
PHASES = [
    ("A", "Robot is idle or far from the tissue pack; no grasping has happened.", 0.00),
    ("B", "Robot gripper is approaching the tissue pack on the table.",          0.25),
    ("C", "Robot has lifted the tissue pack into the air, holding it above the table.", 0.50),
    ("D", "Robot is moving the held tissue pack toward the human hand.",         0.75),
    ("E", "The tissue pack is in or on the human's hand (task complete).",       1.00),
]


def build_phase_prompt() -> str:
    """The single-shot question. The model output is constrained to one letter."""
    lines = [TASK_DESCRIPTION, "", "Which phase is the task currently in?"]
    for letter, desc, _ in PHASES:
        lines.append(f"{letter}) {desc}")
    lines.append("")
    lines.append("Answer with a single letter (A, B, C, D, or E):")
    return "\n".join(lines)


def phase_letters() -> list[str]:
    return [letter for letter, _, _ in PHASES]


def phase_progress_values() -> list[float]:
    return [p for _, _, p in PHASES]


def expected_progress(phase_probs: dict[str, float]) -> float:
    """Compute expected progress from {letter: probability} dict.

    progress = sum(P(phase) * progress_value)  ∈ [0, 1]
    """
    total = 0.0
    for letter, _, p_value in PHASES:
        total += phase_probs.get(letter, 0.0) * p_value
    return float(max(0.0, min(1.0, total)))


# === Optional: multi-aspect probing (deeper analysis beyond single phase) ===
# Each aspect is an independent yes/no with its own weight. Combine for richer signal.
# Use sparingly — each adds one forward pass per frame.

ASPECT_PROMPTS = {
    "grasped": (
        f"{TASK_DESCRIPTION}\n\n"
        "Is the robot gripper currently holding the blue tissue pack "
        "(off the table, in the air)?\n"
        "Answer with one word: yes or no."
    ),
    "near_hand": (
        f"{TASK_DESCRIPTION}\n\n"
        "Is the blue tissue pack (held by the robot or in midair) within "
        "10 cm of the human hand?\n"
        "Answer with one word: yes or no."
    ),
    "delivered": (
        f"{TASK_DESCRIPTION}\n\n"
        "Is the blue tissue pack resting in or on the human's hand "
        "(no longer held by the robot, or being released right now)?\n"
        "Answer with one word: yes or no."
    ),
}

# Weights for combining aspects into one reward
ASPECT_WEIGHTS = {"grasped": 0.3, "near_hand": 0.3, "delivered": 0.4}
