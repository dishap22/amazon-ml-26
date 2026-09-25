"""Assemble the full feature matrix for candidate pairs.

Column order is ``FEATURE_COLUMNS``. Training and prediction must both call
``build_features`` so a later reorder cannot silently change the model input.
Missing comparisons are NaN. A value of 0 means the two sides were present
and disagreed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from .address_features import address_features_from_records
from .name_features import weighted_jaccard

FEATURE_COLUMNS: list[str] = [
    "name_exact",
    "name_core_exact",
    "name_jaccard",
    "name_levenshtein",
    "name_suffix_agree",
    "name_rare_overlap",
    "name_either_missing",
    "addr_jaccard",
    "addr_house_agree",
    "addr_state_agree",
    "addr_city_agree",
    "addr_postal_agree",
    "addr_either_missing",
]


def iter_pairs(candidates: Mapping[str, Iterable[str]]):
    """Expand a candidate map into ``(source1_id, candidate_id)`` pairs."""
    for source_id, candidate_ids in candidates.items():
        for candidate_id in candidate_ids:
            yield source_id, candidate_id


def _text(record, name: str) -> str | None:
    try:
        value = record[name]
    except (KeyError, IndexError, TypeError):
        return None
    try:
        if value is pd.NA or (not isinstance(value, (str, bytes, bool)) and pd.isna(value)):
            return None
    except TypeError:
        pass
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def _exact(left: str | None, right: str | None) -> float | None:
    if left is None or right is None:
        return None
    return 1.0 if left == right else 0.0


def _lookup(source_lookup, entity_id):
    try:
        return source_lookup.loc[entity_id] if isinstance(source_lookup, pd.DataFrame) else source_lookup[entity_id]
    except KeyError as error:
        raise KeyError(f"no preprocessed record for {entity_id}") from error


def _name_features(left, right, token_weights) -> dict[str, float | None]:
    from rapidfuzz import fuzz

    left_norm = _text(left, "name_norm")
    right_norm = _text(right, "name_norm")
    missing = left_norm is None or right_norm is None
    if missing:
        jaccard = edit = suffix = rare = None
        core = None
    else:
        left_tokens = set(left_norm.split())
        right_tokens = set(right_norm.split())
        jaccard = len(left_tokens & right_tokens) / len(left_tokens | right_tokens)
        edit = fuzz.ratio(left_norm, right_norm) / 100.0
        suffix = 1.0 if (_text(left, "legal_suffix") or "") == (_text(right, "legal_suffix") or "") else 0.0
        rare = weighted_jaccard(left_tokens, right_tokens, token_weights)
        core = _exact(_text(left, "name_core"), _text(right, "name_core"))
    return {
        "name_exact": _exact(left_norm, right_norm),
        "name_core_exact": core,
        "name_jaccard": jaccard,
        "name_levenshtein": edit,
        "name_suffix_agree": suffix,
        "name_rare_overlap": rare,
        "name_either_missing": 1.0 if missing else 0.0,
    }


def build_features(pairs, source_lookup, token_weights: dict[str, float] | None = None) -> pd.DataFrame:
    """Return one row per candidate pair, columns exactly ``FEATURE_COLUMNS``.

    ``pairs`` is an iterable of ``(source1_entity_id, candidate_entity_id)``.
    ``source_lookup`` is a dict or a DataFrame indexed by ``entity_id``.
    ``token_weights`` comes from ``fit_token_weights`` on train names. Without
    it, ``name_rare_overlap`` stays missing.
    """
    rows = []
    for source_id, candidate_id in pairs:
        left = _lookup(source_lookup, source_id)
        right = _lookup(source_lookup, candidate_id)
        row = _name_features(left, right, token_weights)
        row.update(address_features_from_records(left, right))
        rows.append(row)
    frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    return frame.astype("float64")


def build_labels(pairs, ground_truth) -> np.ndarray:
    """Return binary match labels aligned with ``build_features`` rows."""
    labels = [
        1.0 if candidate_id in ground_truth.get(source_id, ()) else 0.0
        for source_id, candidate_id in pairs
    ]
    return np.asarray(labels, dtype=np.float64)


__all__ = [
    "FEATURE_COLUMNS",
    "build_features",
    "build_labels",
    "iter_pairs",
]
