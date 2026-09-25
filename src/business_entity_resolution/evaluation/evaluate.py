"""Scoring — macro-averaged F_0.5, matching the leaderboard metric.

    F_0.5 = (1.25 * P * R) / (0.25 * P + R)

Computed per Source 1 entity, then averaged over ALL Source 1 entities.
Singletons count: an entity with no true matches scores 1.0 when predicted
empty and 0.0 when any match is predicted.
"""

BETA = 0.5


def fbeta_for_entity(predicted: set[str], actual: set[str], beta: float = BETA) -> float:
    """F_beta for a single Source 1 entity. Empty predicted + empty actual -> 1.0."""
    raise NotImplementedError


def macro_fbeta(predictions: dict[str, set[str]], ground_truth: dict[str, set[str]]) -> float:
    """Macro-average `fbeta_for_entity` over every Source 1 entity in ground_truth."""
    raise NotImplementedError


def error_breakdown(predictions, ground_truth):
    """Split errors into false merges vs missed matches, for the write-up."""
    raise NotImplementedError
