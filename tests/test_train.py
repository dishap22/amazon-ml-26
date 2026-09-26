"""Matcher and entity-split tests. Run with `python tests/test_train.py`."""

import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from business_entity_resolution.features.feature_builder import (  # noqa: E402
    BASELINE_COLUMNS, FEATURE_COLUMNS,
)
from business_entity_resolution.models import (  # noqa: E402
    Matcher, fit_from_chunks, train_matcher, train_validation_split, tune_threshold,
)
from business_entity_resolution.evaluation.evaluate import macro_fbeta  # noqa: E402
from business_entity_resolution.models.matcher import (  # noqa: E402
    cross_fit_decisions, decisions_at_threshold,
)


def test_split_is_by_entity_and_deterministic():
    ids = [f"S1-{i}" for i in range(100)]
    train_a, val_a = train_validation_split(ids, 0.2, seed=42)
    train_b, val_b = train_validation_split(ids, 0.2, seed=42)
    assert train_a == train_b and val_a == val_b
    assert set(train_a).isdisjoint(val_a)
    assert set(train_a) | set(val_a) == set(ids)
    assert len(val_a) == 20


def test_threshold_prefers_fewer_false_merges():
    # x is a true match at 0.9. y and z are false merges at 0.6.
    # Entity B is a singleton, so predicting z drops its score to 0.
    ground_truth = {"A": {"x"}, "B": set()}
    threshold = tune_threshold([0.9, 0.6, 0.6], ["A", "A", "B"], ["x", "y", "z"], ground_truth)
    assert threshold > 0.6
    predicted = decisions_at_threshold([0.9, 0.6, 0.6], ["A", "A", "B"], ["x", "y", "z"], threshold)
    assert macro_fbeta(predicted, ground_truth) == 1.0


def test_cross_fit_scores_each_half_at_the_other_halfs_threshold():
    # A wants a threshold in (0.5, 0.7]; B wants one at or below 0.4.
    # One shared threshold scores 0.78 in-sample, but neither entity may
    # choose its own, so A is decided at 0.4 and B at 0.7.
    probabilities = [0.7, 0.5, 0.4]
    groups = ["A", "A", "B"]
    candidates = ["x", "y", "z"]
    truth = {"A": {"x"}, "B": {"z"}}
    in_sample = macro_fbeta(
        decisions_at_threshold(probabilities, groups, candidates,
                               tune_threshold(probabilities, groups, candidates, truth)),
        truth,
    )
    predicted, thresholds = cross_fit_decisions(probabilities, groups, candidates, truth)
    assert sorted(thresholds) == [0.4, 0.7]
    assert predicted.get("A") == {"x", "y"} and not predicted.get("B")
    assert macro_fbeta(predicted, truth) < in_sample


def test_matcher_trains_on_train_entities_only_and_roundtrips(tmp_path=None):
    rows = []
    source_ids = []
    candidate_ids = []
    labels = []
    for index in range(40):
        entity = f"S1-{index}"
        positive = index % 2 == 0
        features = {column: 0.0 for column in FEATURE_COLUMNS}
        features["name_exact"] = 1.0 if positive else 0.0
        features["addr_jaccard"] = 1.0 if positive else 0.0
        rows.append(features)
        source_ids.append(entity)
        candidate_ids.append(f"S2-{index}")
        labels.append(1.0 if positive else 0.0)
    frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    train_ids, val_ids = train_validation_split(source_ids, 0.25, seed=1)
    truth = {
        entity: {candidate} if label == 1.0 else set()
        for entity, candidate, label in zip(source_ids, candidate_ids, labels)
    }
    matcher = train_matcher(
        frame, np.asarray(labels), source_ids, candidate_ids, truth, val_ids,
        {"n_estimators": 20, "learning_rate": 0.2, "max_depth": 2, "seed": 1},
    )
    assert 0.0 < matcher.threshold <= 0.99
    probabilities = matcher.predict_proba(frame)
    assert ((probabilities >= matcher.threshold) == matcher.predict(frame)).all()
    matcher.token_weights = {"cascade": 3.2, "services": 1.1, "__unseen__": 4.0}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "matcher.pkl"
        matcher.save(path)
        loaded = Matcher.load(path)
    assert loaded.threshold == matcher.threshold
    assert loaded.token_weights == matcher.token_weights
    assert loaded.feature_columns == list(FEATURE_COLUMNS)
    assert np.allclose(loaded.predict_proba(frame), probabilities)


def test_loading_a_matcher_without_token_weights_fails():
    # Files written before the weights were saved would silently leave
    # name_rare_overlap missing at prediction time.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "old.pkl"
        with path.open("wb") as handle:
            pickle.dump({"model": None, "threshold": 0.5}, handle)
        try:
            Matcher.load(path)
        except ValueError:
            return
    raise AssertionError("an old matcher file without token weights must not load")


def test_matching_file_uses_lf_and_keeps_singletons():
    from business_entity_resolution.pipeline import write_matching_results

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "matching_results.tsv"
        write_matching_results({"S1-1": ["S2-1", "S2-1"]}, ["S1-1", "S1-2"], path)
        text = path.read_text(encoding="utf-8")
    assert text == (
        "source1_entity_id\tmatched_entity_ids\n"
        "S1-1\tS2-1\n"
        "S1-2\t\n"
    )
    assert "\r" not in text


def test_matcher_saved_before_the_extra_columns_keeps_the_baseline_list():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "old.pkl"
        with path.open("wb") as handle:
            pickle.dump({"model": None, "threshold": 0.4, "token_weights": {"__unseen__": 1.0}}, handle)
        loaded = Matcher.load(path)
    assert loaded.feature_columns == list(BASELINE_COLUMNS)


def test_chunked_fit_reads_training_rows_only():
    rows = []
    for index in range(30):
        positive = index % 2 == 0
        row = {column: (1.0 if positive else 0.0) for column in FEATURE_COLUMNS}
        row["label"] = 1.0 if positive else 0.0
        row["source1_entity_id"] = f"S1-{index}"
        row["candidate_entity_id"] = f"S2-{index}"
        row["is_val"] = index >= 24
        rows.append(row)
    frame = pd.DataFrame(rows)
    with tempfile.TemporaryDirectory() as directory:
        first = Path(directory) / "part-0.parquet"
        second = Path(directory) / "part-1.parquet"
        frame.iloc[:15].to_parquet(first, index=False)
        frame.iloc[15:].to_parquet(second, index=False)
        matcher = fit_from_chunks(
            [first, second],
            {"n_estimators": 15, "max_depth": 2, "learning_rate": 0.3, "min_child_weight": 1, "seed": 1},
        )
        probabilities = matcher.predict_proba(frame[FEATURE_COLUMNS])
        subset = fit_from_chunks(
            [first, second],
            {"n_estimators": 15, "max_depth": 2, "learning_rate": 0.3, "min_child_weight": 1, "seed": 1},
            columns=["name_exact", "addr_jaccard"],
        )
        subset_probabilities = subset.predict_proba(frame)
    assert probabilities[::2].mean() > probabilities[1::2].mean()
    assert subset.feature_columns == ["name_exact", "addr_jaccard"]
    assert len(subset_probabilities) == len(frame)
    assert subset_probabilities[::2].mean() > subset_probabilities[1::2].mean()


if __name__ == "__main__":
    tests = [value for key, value in dict(globals()).items() if key.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} passed")
