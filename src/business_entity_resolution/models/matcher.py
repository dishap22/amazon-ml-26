"""The pairwise matching model: scores a candidate pair, then thresholds it.

Submission rule: any final model must be MIT/Apache-2.0 licensed and at most
8B parameters. The classifier is XGBoost, which is Apache-2.0.
"""

from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from business_entity_resolution.evaluation.evaluate import macro_fbeta
from business_entity_resolution.features.feature_builder import BASELINE_COLUMNS, FEATURE_COLUMNS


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
    "device": "cpu",
    "n_jobs": -1,
}


class Matcher:
    """Wraps the pair classifier, the decision threshold, and the token weights.

    ``token_weights`` are the IDF weights ``name_rare_overlap`` was trained
    with. Prediction must build features with these same weights; without
    them the column is all missing and the model sees inputs it never trained on.
    """

    def __init__(
        self,
        model=None,
        threshold: float = 0.5,
        token_weights: dict[str, float] | None = None,
        feature_columns: list[str] | None = None,
    ):
        self.model = model
        self.threshold = threshold
        self.token_weights = token_weights
        self.feature_columns = list(feature_columns) if feature_columns is not None else None

    def fit(self, features, labels, config: dict | None = None) -> "Matcher":
        """Train the pair classifier. Missing feature values stay missing."""
        import xgboost as xgb

        settings = dict(DEFAULT_XGB)
        if config:
            settings.update(config)
        seed = int(settings.pop("seed", 42))
        self.feature_columns = (
            list(features.columns) if hasattr(features, "columns") else list(FEATURE_COLUMNS)
        )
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

        if self.feature_columns is not None and hasattr(features, "columns"):
            missing = [name for name in self.feature_columns if name not in features.columns]
            if missing:
                raise ValueError(f"feature frame is missing {missing}")
            features = features[self.feature_columns]
        matrix = np.asarray(features, dtype=np.float32)
        if isinstance(self.model, xgb.Booster):
            names = list(features.columns) if hasattr(features, "columns") else None
            return self.model.predict(xgb.DMatrix(matrix, feature_names=names))
        return self.model.predict_proba(matrix)[:, 1]

    def predict(self, features) -> np.ndarray:
        """Binary match decisions at `self.threshold`."""
        return (self.predict_proba(features) >= self.threshold).astype(np.int8)

    def _booster(self):
        import xgboost as xgb

        if isinstance(self.model, xgb.Booster):
            return self.model
        if hasattr(self.model, "get_booster"):
            return self.model.get_booster()
        return None

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        payload = {
            "threshold": self.threshold,
            "token_weights": self.token_weights,
            "feature_columns": list(self.feature_columns or BASELINE_COLUMNS),
        }
        booster = self._booster()
        if booster is not None:
            payload["booster"] = bytes(booster.save_raw(raw_format="ubj"))
        else:
            payload["model"] = self.model
        with temporary.open("wb") as handle:
            pickle.dump(payload, handle)
        temporary.replace(path)

    @classmethod
    def load(cls, path) -> "Matcher":
        import xgboost as xgb

        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        if "token_weights" not in payload:
            raise ValueError(
                f"{path} was saved without token weights, so name_rare_overlap "
                "cannot be rebuilt at prediction time. Retrain with scripts/train.py."
            )
        if payload.get("booster") is not None:
            model = xgb.Booster()
            model.load_model(bytearray(payload["booster"]))
        else:
            model = payload.get("model")
        return cls(
            model=model,
            threshold=float(payload["threshold"]),
            token_weights=payload["token_weights"],
            feature_columns=list(payload.get("feature_columns") or BASELINE_COLUMNS),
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
    desc: str | None = None,
) -> float:
    """Pick the threshold maximising macro F0.5 over Source 1 entities.

    `ground_truth` must include every validation entity, with an empty set for
    singletons. Ties keep the higher threshold, which makes fewer merges.
    A ``desc`` shows a progress bar over the grid under that label.
    """
    if not ground_truth:
        raise ValueError("ground_truth is empty")
    if grid is None:
        grid = np.round(np.linspace(0.05, 0.99, 95), 4)
    grouped: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for probability, group, candidate in zip(probabilities, groups, candidates):
        grouped[group].append((float(probability), str(candidate)))
    best_threshold = float(grid[0])
    best_score = -1.0
    if desc is not None:
        grid = tqdm(grid, desc=desc, unit="threshold")
    for threshold in grid:
        predicted = {
            entity_id: {candidate for probability, candidate in rows if probability >= threshold}
            for entity_id, rows in grouped.items()
        }
        predicted = {entity_id: chosen for entity_id, chosen in predicted.items() if chosen}
        score = macro_fbeta(predicted, ground_truth)
        if score > best_score or (score == best_score and float(threshold) > best_threshold):
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def cross_fit_decisions(
    probabilities,
    groups,
    candidates,
    ground_truth: dict[str, set[str]],
    seed: int = 42,
    desc: str | None = None,
) -> tuple[dict[str, set[str]], list[float]]:
    """Decide each half of the validation entities at the other half's threshold.

    Tuning a threshold on entities and then scoring those same entities
    overstates the score. Scoring these decisions gives an estimate that no
    entity helped choose its own threshold. Returns the decisions for every
    validation entity and the two thresholds.
    """
    ids = sorted(ground_truth)
    if len(ids) < 2:
        raise ValueError("need at least two validation entities to cross-fit")
    probabilities = np.asarray(probabilities, dtype=np.float64)
    groups = np.asarray(groups, dtype=object)
    candidates = np.asarray(candidates, dtype=object)
    order = np.random.default_rng(seed).permutation(len(ids))
    middle = len(ids) // 2
    halves = [{ids[i] for i in order[:middle]}, {ids[i] for i in order[middle:]}]
    predicted: dict[str, set[str]] = {}
    thresholds = []
    for half, (tune_half, score_half) in enumerate((halves, halves[::-1]), start=1):
        tune_rows = np.fromiter((group in tune_half for group in groups), bool, len(groups))
        score_rows = np.fromiter((group in score_half for group in groups), bool, len(groups))
        threshold = tune_threshold(
            probabilities[tune_rows], groups[tune_rows], candidates[tune_rows],
            {entity_id: ground_truth[entity_id] for entity_id in tune_half},
            desc=None if desc is None else f"{desc} half {half}",
        )
        thresholds.append(threshold)
        predicted.update(decisions_at_threshold(
            probabilities[score_rows], groups[score_rows], candidates[score_rows], threshold,
        ))
    return predicted, thresholds
