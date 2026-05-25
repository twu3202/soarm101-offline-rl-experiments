"""SigLIP prompts for napkin-handoff success detection.

Used by vlm_relabel.py to score each frame and find the moment of successful
handoff. Designed for the SO-ARM101 "blue napkin → human hand" task.

Tune these prompts by running validate_vlm.py on a few frames before committing
to a full relabel run — bad prompts = bad reward = wasted IQL training.
"""

# Frames where the task is COMPLETE (napkin is in human hand).
# Multiple phrasings: SigLIP averages over them for robustness.
POSITIVE_PROMPTS = [
    "a blue napkin held in a human hand",
    "a person's hand holding a blue cloth",
    "a human hand grasping a blue napkin",
    "a robotic arm handing a blue napkin to a person",
]

# Frames where the task is NOT YET complete (anything before handoff).
# Includes: idle arm, reaching, lifting from table, mid-air with no hand near.
NEGATIVE_PROMPTS = [
    "a robotic arm with no object in its gripper",
    "a blue napkin sitting on a table",
    "a robotic arm reaching toward a napkin on the table",
    "a robotic arm lifting a blue napkin in the air, no human nearby",
]


def score_to_reward(positive_score: float, negative_score: float) -> float:
    """Combine SigLIP positive/negative similarity into a single [0, 1] progress score.

    SigLIP scores are sigmoid-normalized similarities. We use the margin between
    positive and negative as a more robust signal than either alone.
    """
    # Margin in [-1, 1], remap to [0, 1]
    margin = positive_score - negative_score
    return float(max(0.0, min(1.0, (margin + 1.0) / 2.0)))
