"""Training loop: candidate pairs + labels -> fitted Matcher + threshold."""


def train_matcher(train_pairs, ground_truth, config: dict | None = None):
    """Fit a Matcher and tune its threshold. Returns the fitted Matcher."""
    raise NotImplementedError


def train_validation_split(source1_ids, val_fraction: float = 0.2, seed: int = 42):
    """Split Source 1 entities (not pairs) into train/validation groups.

    Split on entities so no Source 1 entity has pairs on both sides of the split.
    """
    raise NotImplementedError
