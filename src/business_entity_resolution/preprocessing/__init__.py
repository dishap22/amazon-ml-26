"""Public preprocessing API."""

from .normalize_addresses import (
    NormalizedAddress,
    address_tokens,
    extract_postal_code,
    normalize_address,
    normalize_address_parts,
)
from .normalize_names import (
    NormalizedName,
    detect_script,
    name_tokens,
    normalize_name,
    normalize_name_parts,
    strip_legal_suffix,
)
from .records import preprocess_records, preprocess_sources

__all__ = [
    "NormalizedAddress",
    "NormalizedName",
    "address_tokens",
    "detect_script",
    "extract_postal_code",
    "name_tokens",
    "normalize_address",
    "normalize_address_parts",
    "normalize_name",
    "normalize_name_parts",
    "preprocess_records",
    "preprocess_sources",
    "strip_legal_suffix",
]
