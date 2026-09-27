"""Training loop: candidate pairs + labels -> fitted Matcher + threshold.

Full-data fits read feature parquet chunks. One chunk is one batch of Source 1
entities, so the pair table never has to sit in memory all at once.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm import tqdm

from business_entity_resolution.features.feature_builder import FEATURE_COLUMNS
from business_entity_resolution.progress import log

from .matcher import DEFAULT_XGB, Matcher, tune_threshold


def train_validation_split(source1_ids, val_fraction: float = 0.2, seed: int = 42):
    """Split Source 1 entities (not pairs) into train and validation groups.

    The two groups are disjoint and together cover every id once. With more
    than one entity, both sides are non-empty.
    """
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    ids = list(dict.fromkeys(source1_ids))
    if len(ids) < 2:
        raise ValueError("need at least two Source 1 entities to split")
    order = np.random.default_rng(seed).permutation(len(ids))
    n_val = min(len(ids) - 1, max(1, int(round(len(ids) * val_fraction))))
    val_positions = set(order[:n_val].tolist())
    train_ids = [entity_id for index, entity_id in enumerate(ids) if index not in val_positions]
    val_ids = [entity_id for index, entity_id in enumerate(ids) if index in val_positions]
    return train_ids, val_ids


def train_matcher(
    features,
    labels,
    source_ids,
    candidate_ids,
    ground_truth: dict[str, set[str]],
    val_ids,
    config: dict | None = None,
) -> Matcher:
    """Fit on train entities and set the threshold from validation entities.

    `source_ids[i]` is the Source 1 entity of feature row i. Validation
    entities, including those with no candidate rows, are the only rows used
    to choose the threshold.
    """
    val_ids = set(val_ids)
    source_ids = np.asarray(source_ids)
    candidate_ids = np.asarray(candidate_ids)
    labels = np.asarray(labels)
    is_val = np.array([entity_id in val_ids for entity_id in source_ids], dtype=bool)
    if not (~is_val).any():
        raise ValueError("training split has no candidate rows")

    config = dict(config or {})
    seed = int(config.get("seed", 42))
    matcher = Matcher().fit(features.iloc[~is_val] if hasattr(features, "iloc") else features[~is_val],
                             labels[~is_val], config)
    val_truth = {entity_id: set(ground_truth.get(entity_id, ())) for entity_id in val_ids}
    if is_val.any():
        probabilities = matcher.predict_proba(
            features.iloc[is_val] if hasattr(features, "iloc") else features[is_val]
        )
        groups = source_ids[is_val]
        candidates = candidate_ids[is_val]
    else:
        probabilities, groups, candidates = [], [], []
    matcher.threshold = tune_threshold(probabilities, groups, candidates, val_truth)
    matcher.validation_ids = val_ids
    matcher.seed = seed
    return matcher


class FeatureChunkIter:
    """Yields training rows from feature parquet chunks, one file at a time."""

    def __init__(self, paths, columns=None):
        import xgboost as xgb

        class _Iter(xgb.DataIter):
            def __init__(self, files, feature_columns):
                self.files = [Path(path) for path in files]
                self.feature_columns = list(feature_columns)
                self.index = 0
                self.passes = 0
                self.bar = None
                super().__init__()

            def reset(self):
                self.index = 0
                if self.bar is not None:
                    self.bar.close()
                    self.bar = None

            def next(self, input_data):
                if self.bar is None and self.index == 0:
                    # QuantileDMatrix reads every file several times
                    # (sketching, then data), so number each pass.
                    self.passes += 1
                    self.bar = tqdm(total=len(self.files), unit="chunk",
                                    desc=f"matrix pass {self.passes}")
                while self.index < len(self.files):
                    path = self.files[self.index]
                    self.index += 1
                    self.bar.update(1)
                    table = pq.read_table(path, columns=[*self.feature_columns, "label", "is_val"])
                    table = table.filter(pc.equal(table["is_val"], False))
                    if table.num_rows == 0:
                        continue
                    frame = table.select([*self.feature_columns, "label"]).to_pandas()
                    input_data(data=frame[self.feature_columns], label=frame["label"])
                    return 1
                if self.bar is not None:
                    self.bar.close()
                    self.bar = None
                return 0

        self._iter = _Iter(paths, columns or FEATURE_COLUMNS)

    @property
    def iterator(self):
        return self._iter


def _round_progress(rounds: int):
    """xgboost callback: a tqdm bar over boosting rounds with the train logloss."""
    import xgboost as xgb

    class _Progress(xgb.callback.TrainingCallback):
        def before_training(self, model):
            self.bar = tqdm(total=rounds, desc="boosting", unit="round")
            return model

        def after_iteration(self, model, epoch, evals_log):
            losses = evals_log.get("train", {}).get("logloss")
            if losses:
                self.bar.set_postfix(logloss=f"{losses[-1]:.5f}", refresh=False)
            self.bar.update(1)
            return False

        def after_training(self, model):
            self.bar.close()
            return model

    return _Progress()


def fit_from_chunks(paths, config: dict | None = None, columns=None,
                    checkpoint_dir=None) -> Matcher:
    """Fit the trees on training rows stored in feature parquet chunks.

    ``columns`` selects which feature columns the trees see. The saved
    matcher remembers that list so prediction uses the same ones.

    ``checkpoint_dir``, if given, periodically saves the in-progress booster
    there during training -- a crash-recovery artifact only. Nothing here
    ever reads a checkpoint back in: every call starts a fresh fit from round
    0. Do not add auto-resume without also guarding against a stale
    checkpoint being picked up from an unrelated or edited run.
    """
    import xgboost as xgb

    feature_columns = list(columns or FEATURE_COLUMNS)
    settings = dict(DEFAULT_XGB)
    if config:
        settings.update(config)
    rounds = int(settings.pop("n_estimators", 300))
    seed = int(settings.pop("seed", 42))
    settings.pop("objective", None)
    settings.pop("eval_metric", None)
    settings.pop("tree_method", None)
    device = settings.pop("device", "cpu")
    threads = settings.pop("n_jobs", -1)
    iterator = FeatureChunkIter(paths, feature_columns).iterator
    log(f"building training matrix from {len(paths)} chunks, {len(feature_columns)} features")
    matrix = xgb.QuantileDMatrix(iterator)
    log(f"training matrix {matrix.num_row():,} rows; {rounds} rounds on {device}")
    # The train logloss is cheap: xgboost caches predictions on the training matrix.
    callbacks = [_round_progress(rounds)]
    if checkpoint_dir is not None:
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        callbacks.append(xgb.callback.TrainingCheckPoint(
            directory=checkpoint_dir, name="matcher",
        ))
    booster = xgb.train(
        {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "device": device,
            "eta": settings.pop("learning_rate", 0.05),
            "max_depth": settings.pop("max_depth", 6),
            "subsample": settings.pop("subsample", 0.8),
            "colsample_bytree": settings.pop("colsample_bytree", 0.8),
            "min_child_weight": settings.pop("min_child_weight", 5),
            "nthread": threads,
            "seed": seed,
        },
        matrix,
        num_boost_round=rounds,
        evals=[(matrix, "train")],
        verbose_eval=False,
        callbacks=callbacks,
    )
    log("fit finished")
    matcher = Matcher(
        model=booster,
        token_weights=settings.pop("token_weights", None),
        feature_columns=feature_columns,
    )
    matcher.seed = seed
    return matcher
