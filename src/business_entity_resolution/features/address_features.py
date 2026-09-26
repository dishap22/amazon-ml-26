"""Pairwise similarity features over business addresses.

An empty component is unknown, not a disagreement. House-number or state
disagreement is recorded as 0 and is not treated as a rejection.
"""

from __future__ import annotations

import pandas as pd

from business_entity_resolution.preprocessing.normalize_addresses import (
    normalize_address_parts,
)


def as_text(value) -> str | None:
    """Empty, null, or non-text values are missing."""
    try:
        if value is pd.NA or (not isinstance(value, (str, bytes, bool)) and pd.isna(value)):
            return None
    except TypeError:
        return None
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def series_text(values: pd.Series) -> pd.Series:
    """Vectorised `as_text` that keeps missing values as pandas NA."""
    text = values.astype("string").str.strip()
    return text.mask(text.eq("") | text.isna())


def series_optional(values: pd.Series) -> list[str | None]:
    """`series_text` as a Python list, with NA turned into None."""
    return [None if pd.isna(value) else value for value in series_text(values).tolist()]


def token_overlap(addr_a: str, addr_b: str, country: str | None = None) -> float | None:
    """Token-set Jaccard overlap of two addresses, or None if either is empty."""
    left = normalize_address_parts(addr_a, country)
    right = normalize_address_parts(addr_b, country)
    if left.address_missing or right.address_missing:
        return None
    left_tokens = set(left.address_norm.split())
    right_tokens = set(right.address_norm.split())
    if not left_tokens or not right_tokens:
        return None
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def postal_code_match(
    addr_a: str,
    addr_b: str,
    country: str | None = None,
) -> float | None:
    """1.0 / 0.0 when both postal codes are present, None when either is missing."""
    left = normalize_address_parts(addr_a, country).postal_code or None
    right = normalize_address_parts(addr_b, country).postal_code or None
    if left is None or right is None:
        return None
    return 1.0 if left == right else 0.0


def _agree(left: str | None, right: str | None) -> float | None:
    if not left or not right:
        return None
    return 1.0 if left == right else 0.0


def address_feature_vector(
    addr_a: str,
    addr_b: str,
    country: str | None = None,
) -> dict[str, float | None]:
    """Address features for one pair. Both sides use the same country rules."""
    left = normalize_address_parts(addr_a, country) if isinstance(addr_a, str) else None
    right = normalize_address_parts(addr_b, country) if isinstance(addr_b, str) else None
    if left is None or right is None or left.address_missing or right.address_missing:
        return {
            "addr_jaccard": None,
            "addr_house_agree": None,
            "addr_state_agree": None,
            "addr_city_agree": None,
            "addr_postal_agree": None,
            "addr_either_missing": 1.0,
        }
    left_tokens = set(left.address_norm.split())
    right_tokens = set(right.address_norm.split())
    overlap = None
    if left_tokens and right_tokens:
        overlap = len(left_tokens & right_tokens) / len(left_tokens | right_tokens)
    return {
        "addr_jaccard": overlap,
        "addr_house_agree": _agree(left.house_number, right.house_number),
        "addr_state_agree": _agree(left.state, right.state),
        "addr_city_agree": _agree(left.city, right.city),
        "addr_postal_agree": _agree(left.postal_code, right.postal_code),
        "addr_either_missing": 0.0,
    }


def _field(record, name: str) -> str | None:
    try:
        return as_text(record[name])
    except (KeyError, IndexError, TypeError):
        return None


def _is_missing_address(record) -> bool:
    try:
        value = record["address_missing"]
    except (KeyError, IndexError, TypeError):
        value = True
    if as_text(value) is None and not isinstance(value, (bool, int)):
        try:
            if pd.isna(value):
                return True
        except TypeError:
            return True
    return bool(value) or _field(record, "address_norm") is None


def address_features_from_records(left, right) -> dict[str, float | None]:
    """Compare already-preprocessed address fields. Countries may differ."""
    left_missing = _is_missing_address(left)
    right_missing = _is_missing_address(right)
    if left_missing or right_missing:
        return {
            "addr_jaccard": None,
            "addr_house_agree": None,
            "addr_state_agree": None,
            "addr_city_agree": None,
            "addr_postal_agree": None,
            "addr_either_missing": 1.0,
        }
    left_tokens = set(_field(left, "address_norm").split())
    right_tokens = set(_field(right, "address_norm").split())
    overlap = None
    if left_tokens and right_tokens:
        overlap = len(left_tokens & right_tokens) / len(left_tokens | right_tokens)
    return {
        "addr_jaccard": overlap,
        "addr_house_agree": _agree(_field(left, "house_number"), _field(right, "house_number")),
        "addr_state_agree": _agree(_field(left, "state"), _field(right, "state")),
        "addr_city_agree": _agree(_field(left, "city"), _field(right, "city")),
        "addr_postal_agree": _agree(_field(left, "postal_code"), _field(right, "postal_code")),
        "addr_either_missing": 0.0,
    }


def address_features_from_frames(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    """Column-wise address features aligned with the address ``FEATURE_COLUMNS``."""
    left_norm = series_text(left["address_norm"])
    right_norm = series_text(right["address_norm"])
    missing = (
        left["address_missing"].fillna(True).astype(bool)
        | right["address_missing"].fillna(True).astype(bool)
        | left_norm.isna()
        | right_norm.isna()
    )
    overlap = []
    for left_text, right_text, is_missing in zip(
        series_optional(left["address_norm"]),
        series_optional(right["address_norm"]),
        missing.tolist(),
    ):
        if is_missing or not left_text or not right_text:
            overlap.append(None)
            continue
        left_tokens = set(left_text.split())
        right_tokens = set(right_text.split())
        if not left_tokens or not right_tokens:
            overlap.append(None)
        else:
            overlap.append(len(left_tokens & right_tokens) / len(left_tokens | right_tokens))

    def agree(column: str) -> list[float | None]:
        left_values = series_optional(left[column])
        right_values = series_optional(right[column])
        return [
            None if is_missing else _agree(left_value, right_value)
            for is_missing, left_value, right_value in zip(
                missing.tolist(), left_values, right_values,
            )
        ]

    return pd.DataFrame({
        "addr_jaccard": overlap,
        "addr_house_agree": agree("house_number"),
        "addr_state_agree": agree("state"),
        "addr_city_agree": agree("city"),
        "addr_postal_agree": agree("postal_code"),
        "addr_either_missing": missing.astype(float),
    })
