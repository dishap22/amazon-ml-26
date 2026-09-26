"""The pairwise matching model: scores a candidate pair, then thresholds it.

Submission rule: any final model must be MIT/Apache-2.0 licensed and at most
8B parameters. The classifier is XGBoost, which is Apache-2.0.
"""

from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from business_entity_resolution.evaluation.evaluate import macro_fbeta


DEFAULT_XGB = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "n_jobs": -1,
}


class Matcher:
    """Wraps the pair classifier, the decision threshold, and the token weights.

    ``token_weights`` are the IDF weights ``name_rare_overlap`` was trained
    with. Prediction must build features with these same weights; without
    them the column is all missing and the model sees inputs it never trained on.
    """

    def __init__(self, model=None, threshold: float = 0.5, token_weights: dict[str, float] | None = None):
        self.model = model
        self.threshold = threshold
        self.token_weights = token_weights

    def fit(self, features, labels, config: dict | None = None) -> "Matcher":
        """Train the pair classifier. Missing feature values stay missing."""
        import xgboost as xgb

        settings = dict(DEFAULT_XGB)
        if config:
            settings.update(config)
        seed = int(settings.pop("seed", 42))
        self.model = xgb.XGBClassifier(random_state=seed, **settings)
        self.model.fit(np.asarray(features, dtype=np.float64), np.asarray(labels))
        return self

    def predict_proba(self, features) -> np.ndarray:
        """Match probability per candidate pair."""
        if self.model is None:
            raise RuntimeError("Matcher.fit must be called before predict_proba")
        if len(features) == 0:
            return np.empty(0, dtype=np.float64)
        import xgboost as xgb

        matrix = np.asarray(features, dtype=np.float32)
        if isinstance(self.model, xgb.Booster):
            names = list(features.columns) if hasattr(features, "columns") else None
            return self.model.predict(xgb.DMatrix(matrix, feature_names=names))
        return self.model.predict_proba(matrix)[:, 1]

    def predict(self, features) -> np.ndarray:
        """Binary match decisions at `self.threshold`."""
        return (self.predict_proba(features) >= self.threshold).astype(np.int8)

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("wb") as handle:
            pickle.dump({
                "model": self.model,
                "threshold": self.threshold,
                "token_weights": self.token_weights,
            }, handle)
        temporary.replace(path)

    @classmethod
    def load(cls, path) -> "Matcher":
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        if "token_weights" not in payload:
            raise ValueError(
                f"{path} was saved without token weights, so name_rare_overlap "
                "cannot be rebuilt at prediction time. Retrain with scripts/train.py."
            )
        return cls(
            model=payload["model"],
            threshold=float(payload["threshold"]),
            token_weights=payload["token_weights"],
        )


def decisions_at_threshold(probabilities, groups, candidates, threshold: float) -> dict[str, set[str]]:
    """Candidate ids whose score is at least `threshold`, grouped by Source 1 entity."""
    predicted: dict[str, set[str]] = defaultdict(set)
    for probability, group, candidate in zip(probabilities, groups, candidates):
        if probability >= threshold:
            predicted[group].add(candidate)
    return predicted


def tune_threshold(
    probabilities,
    groups,
    candidates,
    ground_truth: dict[str, set[str]],
    grid: np.ndarray | None = None,
) -> float:
    """Pick the threshold maximising macro F0.5 over Source 1 entities.

    `ground_truth` must include every validation entity, with an empty set for
    singletons. Ties keep the higher threshold, which makes fewer merges.
    """
    if not ground_truth:
        raise ValueError("ground_truth is empty")
    if grid is None:
        grid = np.round(np.linspace(0.05, 0.99, 95), 4)
    best_threshold = float(grid[0])
    best_score = -1.0
    for threshold in grid:
        score = macro_fbeta(
            decisions_at_threshold(probabilities, groups, candidates, float(threshold)),
            ground_truth,
        )
        if score > best_score or (score == best_score and float(threshold) > best_threshold):
            best_score = score
            best_threshold = float(threshold)
    return best_threshold
