"""Business-name normalisation.

Handles the name noise described in the problem statement: legal-suffix
variants (Corp/Corporation, Pvt/Private, Ltd/Limited), punctuation ("&" vs
"and"), DBA/trade names, word-order transpositions, typos and transliteration.
"""

# Map a canonical suffix -> the surface forms that should collapse onto it.
# Extend as EDA turns up more variants.
LEGAL_SUFFIXES: dict[str, set[str]] = {
    # "limited": {"ltd", "ltd.", "limited"},
}


def normalize_name(name: str) -> str:
    """Return a canonical form of `name` for comparison and blocking.

    Should be idempotent: normalize_name(normalize_name(x)) == normalize_name(x).
    """
    raise NotImplementedError


def strip_legal_suffix(name: str) -> str:
    """Drop trailing legal suffixes (Inc, LLC, Pvt Ltd, SARL, SAS, ...)."""
    raise NotImplementedError


def name_tokens(name: str) -> list[str]:
    """Tokenise a normalised name into comparison tokens."""
    raise NotImplementedError
