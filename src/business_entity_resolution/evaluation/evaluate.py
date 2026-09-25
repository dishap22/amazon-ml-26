"""Scoring — macro-averaged F_0.5, matching the leaderboard metric.

    F_0.5 = (1.25 * P * R) / (0.25 * P + R)

Computed per Source 1 entity, then averaged over ALL Source 1 entities.
Singletons count: an entity with no true matches scores 1.0 when predicted
empty and 0.0 when any match is predicted.

Also scores the blocking stage: recall ceiling, oracle F_0.5 (what a perfect
matcher would get on these candidates) and reduction ratio.
"""

from collections import defaultdict

BETA = 0.5


def fbeta_for_entity(predicted: set[str], actual: set[str], beta: float = BETA) -> float:
    """F_beta for a single Source 1 entity. Empty predicted + empty actual -> 1.0."""
    if not actual:
        return 0.0 if predicted else 1.0
    tp = len(predicted & actual)
    if tp == 0:
        return 0.0
    p = tp / len(predicted)
    r = tp / len(actual)
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r)


def per_entity_scores(predictions: dict[str, set[str]],
                      ground_truth: dict[str, set[str]],
                      beta: float = BETA) -> dict[str, float]:
    """F_beta for every Source 1 entity in ground_truth.

    An entity missing from `predictions` counts as predicted empty -- the
    leaderboard rejects such a file outright, so check it with the validator.
    """
    return {s1: fbeta_for_entity(predictions.get(s1, set()), actual, beta)
            for s1, actual in ground_truth.items()}


def macro_fbeta(predictions: dict[str, set[str]], ground_truth: dict[str, set[str]]) -> float:
    """Macro-average `fbeta_for_entity` over every Source 1 entity in ground_truth."""
    if not ground_truth:
        raise ValueError("ground_truth is empty")
    scores = per_entity_scores(predictions, ground_truth)
    return sum(scores.values()) / len(scores)


def macro_fbeta_by_group(predictions, ground_truth, groups: dict[str, str]) -> dict[str, float]:
    """Macro F_beta split by a label per Source 1 entity (e.g. country).

    `groups` maps source1_entity_id -> label; unlabelled entities go to "?".
    """
    totals, counts = defaultdict(float), defaultdict(int)
    for s1, score in per_entity_scores(predictions, ground_truth).items():
        g = groups.get(s1, "?")
        totals[g] += score
        counts[g] += 1
    return {g: totals[g] / counts[g] for g in sorted(totals)}


def error_breakdown(predictions, ground_truth):
    """Split errors into false merges vs missed matches, for the write-up.

    Pair counts: tp, false_merges (fp), missed (fn). Entity counts: how the
    singletons fared, and how many non-singletons lost score to precision vs
    recall. `score_lost_*` attributes each entity's (1 - F) to singleton false
    merges, empty predictions on matched entities, or partial overlap.
    """
    b = defaultdict(int)
    lost = defaultdict(float)
    for s1, actual in ground_truth.items():
        pred = predictions.get(s1, set())
        tp = len(pred & actual)
        fp = len(pred) - tp
        fn = len(actual) - tp
        b["tp"] += tp
        b["false_merges"] += fp
        b["missed"] += fn
        loss = 1.0 - fbeta_for_entity(pred, actual)

        if not actual:
            b["singletons"] += 1
            if pred:
                b["singletons_false_merged"] += 1
                lost["singleton_false_merge"] += loss
            continue
        b["matched_entities"] += 1
        if not pred:
            b["matched_predicted_empty"] += 1
            lost["predicted_empty"] += loss
        elif fp == 0 and fn == 0:
            b["matched_perfect"] += 1
        else:
            b["matched_with_fp"] += fp > 0
            b["matched_with_fn"] += fn > 0
            lost["partial_overlap"] += loss

    n = len(ground_truth)
    out = dict(b)
    out["pair_precision"] = b["tp"] / max(b["tp"] + b["false_merges"], 1)
    out["pair_recall"] = b["tp"] / max(b["tp"] + b["missed"], 1)
    # Divided by n: these three sum to 1 - macro F_beta.
    for k in ("singleton_false_merge", "predicted_empty", "partial_overlap"):
        out[f"score_lost_{k}"] = lost[k] / n
    return out


def candidate_report(candidates: dict[str, set[str]], ground_truth: dict[str, set[str]],
                     n_targets: int | None = None) -> dict[str, float]:
    """Blocking quality for a candidate set.

    - recall_ceiling: share of true pairs present among the candidates.
    - oracle_fbeta: macro F_beta if the matcher kept exactly the true pairs
      in the candidate set -- the real upper bound for our metric.
    - entities_fully_covered: matched entities with every true pair covered.
    - reduction_ratio: 1 - |candidate pairs| / (|S1| * n_targets), where
      n_targets is the number of S2+S3 records (skipped if not given).
    """
    true_pairs = covered = n_cand = full = matched = 0
    sizes = []
    oracle = {}
    for s1, actual in ground_truth.items():
        cand = candidates.get(s1, set())
        hit = cand & actual
        true_pairs += len(actual)
        covered += len(hit)
        n_cand += len(cand)
        sizes.append(len(cand))
        oracle[s1] = hit
        if actual:
            matched += 1
            full += len(hit) == len(actual)

    sizes.sort()
    n = len(ground_truth)
    report = {
        "recall_ceiling": covered / max(true_pairs, 1),
        "oracle_fbeta": macro_fbeta(oracle, ground_truth),
        "entities_fully_covered": full / max(matched, 1),
        "candidate_pairs": n_cand,
        "candidates_per_entity_mean": n_cand / n,
        "candidates_per_entity_p50": sizes[n // 2],
        "candidates_per_entity_p99": sizes[min(int(n * 0.99), n - 1)],
        "entities_without_candidates": sum(1 for s in sizes if s == 0) / n,
    }
    if n_targets:
        report["reduction_ratio"] = 1.0 - n_cand / (n * n_targets)
    return report


def _fmt(v) -> str:
    if not isinstance(v, float):
        return str(v)
    # Reduction ratios sit at 0.99999x; 4 d.p. would print them all as 1.0000.
    return f"{v:.8f}" if 0.9999 < v < 1 else f"{v:.4f}"


def format_report(report: dict) -> str:
    """One `key  value` line per metric, floats to 4 d.p."""
    width = max(map(len, report))
    return "\n".join(f"{k:<{width}}  {_fmt(v)}" for k, v in report.items())
