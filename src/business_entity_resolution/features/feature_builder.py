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

from .address_features import address_features_from_frames, series_optional, series_text
from .name_features import suffix_agreement, weighted_jaccard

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


def _exact(left: str | None, right: str | None) -> float | None:
    if left is None or right is None:
        return None
    return 1.0 if left == right else 0.0


def _aligned(source_lookup, left_ids, right_ids) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not isinstance(source_lookup, pd.DataFrame):
        source_lookup = pd.DataFrame.from_dict(source_lookup, orient="index")
    return (
        source_lookup.loc[list(left_ids)].reset_index(drop=True),
        source_lookup.loc[list(right_ids)].reset_index(drop=True),
    )


def build_features(pairs, source_lookup, token_weights: dict[str, float] | None = None) -> pd.DataFrame:
    """Return one row per candidate pair, columns exactly ``FEATURE_COLUMNS``.

    Both sides are aligned once. The edit score uses ``rapidfuzz.process.cpdist``.
    ``name_levenshtein`` is that Indel ratio, kept under its existing name so a
    saved model still lines up. ``token_weights`` comes from
    ``fit_token_weights`` on train names. Without it, ``name_rare_overlap``
    stays missing.
    """
    from rapidfuzz import fuzz, process

    pair_list = list(pairs)
    if not pair_list:
        return pd.DataFrame(columns=FEATURE_COLUMNS).astype("float64")
    left_ids = [source_id for source_id, _ in pair_list]
    right_ids = [candidate_id for _, candidate_id in pair_list]
    left, right = _aligned(source_lookup, left_ids, right_ids)
    left_names = series_text(left["name_norm"])
    right_names = series_text(right["name_norm"])
    left_cores = series_optional(left["name_core"])
    right_cores = series_optional(right["name_core"])
    left_suffixes = series_optional(left["legal_suffix"])
    right_suffixes = series_optional(right["legal_suffix"])
    left_name_list = series_optional(left["name_norm"])
    right_name_list = series_optional(right["name_norm"])
    present = left_names.notna() & right_names.notna()
    filled_left = left_names.fillna("").tolist()
    filled_right = right_names.fillna("").tolist()
    edits = np.asarray(process.cpdist(
        filled_left, filled_right, scorer=fuzz.ratio, workers=-1,
    ), dtype=np.float64) / 100.0

    exact, cores, jaccards, suffixes, rares, missing_flags, ratios = (
        [], [], [], [], [], [], [],
    )
    for index, names_present in enumerate(present.tolist()):
        if not names_present:
            exact.append(None)
            cores.append(None)
            jaccards.append(None)
            ratios.append(None)
            suffixes.append(None)
            rares.append(None)
            missing_flags.append(1.0)
            continue
        left_tokens = set(left_name_list[index].split())
        right_tokens = set(right_name_list[index].split())
        union = left_tokens | right_tokens
        exact.append(_exact(left_name_list[index], right_name_list[index]))
        cores.append(_exact(left_cores[index], right_cores[index]))
        jaccards.append(None if not union else len(left_tokens & right_tokens) / len(union))
        ratios.append(float(edits[index]))
        suffixes.append(suffix_agreement(left_suffixes[index], right_suffixes[index]))
        rares.append(weighted_jaccard(left_tokens, right_tokens, token_weights))
        missing_flags.append(0.0)

    frame = pd.DataFrame({
        "name_exact": exact,
        "name_core_exact": cores,
        "name_jaccard": jaccards,
        "name_levenshtein": ratios,
        "name_suffix_agree": suffixes,
        "name_rare_overlap": rares,
        "name_either_missing": missing_flags,
    })
    return pd.concat(
        [frame, address_features_from_frames(left, right)], axis=1,
    )[FEATURE_COLUMNS].astype("float64")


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
