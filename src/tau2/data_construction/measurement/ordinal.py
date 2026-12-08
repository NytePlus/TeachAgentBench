"""General five-level ordinal scale for scored student-model dimensions."""

FIVE_LEVEL_LABELS = {
    1: "very weak",
    2: "weak",
    3: "moderate",
    4: "strong",
    5: "very strong",
}


def five_level_label(score: int) -> str:
    """Convert a 1–5 score to its model-facing qualitative level."""
    try:
        return FIVE_LEVEL_LABELS[score]
    except KeyError as exc:
        raise ValueError(f"Score must be from 1 to 5: {score}") from exc
