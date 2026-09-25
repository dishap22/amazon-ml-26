"""Assemble the full feature matrix for candidate pairs.

Keep column order stable between training and inference — a silent reorder
is the classic source of a model that scores well offline and fails on test.
"""

FEATURE_COLUMNS: list[str] = [
    # "name_jaccard", "name_levenshtein", "addr_token_overlap", ...
]


def build_features(pairs, source_lookup):
    """Return a feature matrix (n_pairs x len(FEATURE_COLUMNS)) for candidate pairs."""
    raise NotImplementedError


def build_labels(pairs, ground_truth):
    """Return binary match labels aligned with `build_features` rows (training only)."""
    raise NotImplementedError
