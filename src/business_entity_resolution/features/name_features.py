"""Pairwise similarity features over business names."""


def jaccard_tokens(name_a: str, name_b: str) -> float:
    """Token-set Jaccard similarity."""
    raise NotImplementedError


def levenshtein_ratio(name_a: str, name_b: str) -> float:
    """Normalised edit distance, in [0, 1]."""
    raise NotImplementedError


def tfidf_cosine(name_a: str, name_b: str, vectorizer) -> float:
    """Cosine similarity over character n-gram TF-IDF vectors."""
    raise NotImplementedError


def name_feature_vector(name_a: str, name_b: str) -> dict[str, float]:
    """All name features for one pair, as {feature_name: value}."""
    raise NotImplementedError
