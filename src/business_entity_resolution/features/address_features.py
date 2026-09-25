"""Pairwise similarity features over business addresses.

Remember addresses are often partial — an empty or missing component should
produce an explicit "unknown" signal rather than a misleading 0.0.
"""


def token_overlap(addr_a: str, addr_b: str) -> float:
    """Token-set overlap (Jaccard or containment) between two addresses."""
    raise NotImplementedError


def postal_code_match(addr_a: str, addr_b: str) -> float | None:
    """1.0 / 0.0 when both postal codes are present, None when either is missing."""
    raise NotImplementedError


def address_feature_vector(addr_a: str, addr_b: str, country: str | None = None) -> dict[str, float]:
    """All address features for one pair, as {feature_name: value}."""
    raise NotImplementedError
