"""Metric tests. Run with `python tests/test_evaluate.py` (or pytest)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from business_entity_resolution.evaluation.evaluate import (  # noqa: E402
    candidate_report, error_breakdown, fbeta_for_entity, macro_fbeta, macro_fbeta_by_group,
)


def close(a, b, tol=1e-9):
    return abs(a - b) < tol


def test_problem_statement_example():
    # Precision 2/3, recall 1 -> 0.714 per the problem statement.
    f = fbeta_for_entity({"S2-00047", "S2-00193", "S3-00812"}, {"S2-00047", "S3-00812"})
    assert close(f, 1.25 * (2 / 3) / (0.25 * (2 / 3) + 1))
    assert round(f, 3) == 0.714


def test_singleton_rule():
    assert fbeta_for_entity(set(), set()) == 1.0
    assert fbeta_for_entity({"S2-1"}, set()) == 0.0


def test_zero_overlap_and_empty_prediction():
    assert fbeta_for_entity(set(), {"S2-1"}) == 0.0
    assert fbeta_for_entity({"S2-2"}, {"S2-1"}) == 0.0


def test_precision_weighted_over_recall():
    actual = {"a", "b", "c", "d"}
    half_recall = fbeta_for_entity({"a", "b"}, actual)            # P=1,  R=.5
    half_precision = fbeta_for_entity(actual | {"x", "y", "z", "w"}, actual)  # P=.5, R=1
    assert half_recall > half_precision


def test_macro_average_counts_every_entity():
    gt = {"S1-1": {"S2-1"}, "S1-2": set(), "S1-3": {"S3-1"}}
    preds = {"S1-1": {"S2-1"}, "S1-2": set()}  # S1-3 missing -> treated as empty
    assert close(macro_fbeta(preds, gt), 2 / 3)
    by = macro_fbeta_by_group(preds, gt, {"S1-1": "US", "S1-2": "US", "S1-3": "India"})
    assert by == {"India": 0.0, "US": 1.0}


def test_error_breakdown_losses_sum_to_one_minus_score():
    gt = {"S1-1": {"a", "b"}, "S1-2": set(), "S1-3": {"c"}, "S1-4": {"d"}}
    preds = {"S1-1": {"a", "x"}, "S1-2": {"y"}, "S1-3": set(), "S1-4": {"d"}}
    b = error_breakdown(preds, gt)
    assert (b["tp"], b["false_merges"], b["missed"]) == (2, 2, 2)
    assert b["singletons_false_merged"] == 1 and b["matched_predicted_empty"] == 1
    lost = sum(v for k, v in b.items() if k.startswith("score_lost_"))
    assert close(lost, 1 - macro_fbeta(preds, gt))


def test_candidate_report():
    gt = {"S1-1": {"a", "b"}, "S1-2": set()}
    cands = {"S1-1": {"a", "z"}, "S1-2": {"q"}}
    r = candidate_report(cands, gt, n_targets=10)
    assert close(r["recall_ceiling"], 0.5)
    # Oracle keeps {a} for S1-1 (P=1, R=.5) and empty for the singleton (1.0).
    assert close(r["oracle_fbeta"], (fbeta_for_entity({"a"}, {"a", "b"}) + 1.0) / 2)
    assert r["entities_fully_covered"] == 0.0
    assert close(r["reduction_ratio"], 1 - 3 / 20)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} passed")
