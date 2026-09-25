"""The pairwise matching model: scores a candidate pair, then thresholds it.

Submission rule: any final model must be MIT/Apache-2.0 licensed and at most
8B parameters.
"""


class Matcher:
    """Wraps the pair classifier and the decision threshold."""

    def __init__(self, model=None, threshold: float = 0.5):
        self.model = model
        self.threshold = threshold

    def fit(self, features, labels) -> "Matcher":
        """Train the pair classifier."""
        raise NotImplementedError

    def predict_proba(self, features):
        """Match probability per candidate pair."""
        raise NotImplementedError

    def predict(self, features):
        """Binary match decisions at `self.threshold`."""
        raise NotImplementedError

    def save(self, path) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, path) -> "Matcher":
        raise NotImplementedError


def tune_threshold(probabilities, labels, groups) -> float:
    """Pick the threshold maximising macro F_0.5 on a validation split.

    F_0.5 is macro-averaged per Source 1 entity, so tune over entity groups,
    not over a flat pool of pairs.
    """
    raise NotImplementedError
