"""Pairwise similarity features over business names.

A missing name stays missing. Comparisons return None instead of 0 so a
model can tell "unknown" from "these names disagree".
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable

from rapidfuzz import fuzz

from business_entity_resolution.preprocessing.normalize_names import (
    name_tokens,
    normalize_name_parts,
)


def _clean(value) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def jaccard_tokens(name_a: str, name_b: str) -> float | None:
    """Token-set Jaccard similarity of two names, or None if either is empty."""
    return _jaccard(set(name_tokens(name_a)), set(name_tokens(name_b)))


def _jaccard(left: set[str], right: set[str]) -> float | None:
    if not left or not right:
        return None
    return len(left & right) / len(left | right)


def levenshtein_ratio(name_a: str, name_b: str) -> float | None:
    """Normalised edit similarity in [0, 1], or None if either name is empty."""
    left, right = _clean(name_a), _clean(name_b)
    if left is None or right is None:
        return None
    return fuzz.ratio(left, right) / 100.0


def token_set_ratio(name_a: str, name_b: str) -> float | None:
    """Name similarity that keeps shared words and tolerates a typo or an extra word.

    None when either name is empty. This is RapidFuzz ``token_set_ratio``,
    not the exact-token Jaccard already stored as ``name_jaccard``.
    """
    left, right = _clean(name_a), _clean(name_b)
    if left is None or right is None:
        return None
    return fuzz.token_set_ratio(left, right) / 100.0


def tfidf_cosine(name_a: str, name_b: str, vectorizer) -> float | None:
    """Cosine similarity over character n-gram TF-IDF vectors."""
    left, right = _clean(name_a), _clean(name_b)
    if left is None or right is None:
        return None
    from sklearn.metrics.pairwise import cosine_similarity

    vectors = vectorizer.transform([left, right])
    return float(cosine_similarity(vectors[0], vectors[1])[0, 0])


def fit_token_weights(names: Iterable[str]) -> dict[str, float]:
    """Inverse-document-frequency weights from already-normalised names.

    Fit this on train names only. A token that never appears gets
    ``weights["__unseen__"]``, which is higher than any token that does.
    """
    counts: Counter[str] = Counter()
    documents = 0
    for name in names:
        tokens = set(name.split()) if isinstance(name, str) and name.strip() else set()
        if not tokens:
            continue
        documents += 1
        counts.update(tokens)
    if documents == 0:
        return {}
    weights = {
        token: math.log((documents + 1) / (count + 1)) + 1.0
        for token, count in counts.items()
    }
    weights["__unseen__"] = math.log(documents + 1) + 1.0
    return weights


def weighted_jaccard(left: set[str], right: set[str], weights: dict[str, float] | None) -> float | None:
    """Jaccard weighted by token rarity. None when either side or the weights are empty."""
    if not left or not right or not weights:
        return None
    unseen = float(weights.get("__unseen__", 1.0))

    def weight(token: str) -> float:
        return float(weights.get(token, unseen))

    union = left | right
    total = sum(weight(token) for token in union)
    if total == 0:
        return None
    return sum(weight(token) for token in left & right) / total


def scripts_differ(left: str | None, right: str | None) -> float | None:
    """1 when both names have a known script and the scripts are not the same.

    An unknown or missing script stays missing. A Latin name against an Indic
    name is not, by itself, evidence that the businesses differ.
    """
    if not left or not right or left == "unknown" or right == "unknown":
        return None
    return 1.0 if left != right else 0.0


def suffix_agreement(left: str | None, right: str | None) -> float | None:
    """1 or 0 when both suffixes are present. A missing suffix is unknown."""
    if not left or not right:
        return None
    return 1.0 if left == right else 0.0


def _exact(left: str | None, right: str | None) -> float | None:
    if left is None or right is None:
        return None
    return 1.0 if left == right else 0.0


def name_feature_vector(
    name_a: str,
    name_b: str,
    token_weights: dict[str, float] | None = None,
) -> dict[str, float | None]:
    """Name features for one pair.

    Keys match the name columns of ``FEATURE_COLUMNS``. ``name_rare_overlap``
    is None until ``token_weights`` is supplied.
    """
    left = normalize_name_parts(name_a) if isinstance(name_a, str) else None
    right = normalize_name_parts(name_b) if isinstance(name_b, str) else None
    left_norm = left.name_norm if left is not None and left.name_norm else None
    right_norm = right.name_norm if right is not None and right.name_norm else None
    left_core = left.name_core if left is not None and left.name_core else None
    right_core = right.name_core if right is not None and right.name_core else None
    missing = left_norm is None or right_norm is None
    if missing:
        suffix = None
        rare = None
    else:
        suffix = suffix_agreement(left.legal_suffix, right.legal_suffix)
        rare = weighted_jaccard(set(left_norm.split()), set(right_norm.split()), token_weights)
    left_phonetic = left.phonetic_skeleton if left is not None and left.phonetic_skeleton else None
    right_phonetic = right.phonetic_skeleton if right is not None and right.phonetic_skeleton else None
    return {
        "name_exact": _exact(left_norm, right_norm),
        "name_core_exact": _exact(left_core, right_core),
        "name_jaccard": None if missing else _jaccard(set(left_norm.split()), set(right_norm.split())),
        "name_levenshtein": None if missing else levenshtein_ratio(left_norm, right_norm),
        "name_suffix_agree": suffix,
        "name_rare_overlap": rare,
        "name_either_missing": 1.0 if missing else 0.0,
        "name_token_set": None if missing else token_set_ratio(left_norm, right_norm),
        "name_phonetic": None if left_phonetic is None or right_phonetic is None else levenshtein_ratio(left_phonetic, right_phonetic),
        "name_script_differs": None if left is None or right is None else scripts_differ(left.script, right.script),
    }
