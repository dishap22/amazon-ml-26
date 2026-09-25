"""Fuzzy blocking: near-match keys for records exact blocking would miss.

Candidate techniques: character n-gram TF-IDF + approximate nearest
neighbours, MinHash/LSH over token sets, phonetic encodings (Soundex,
Metaphone), sorted-neighbourhood over a canonical sort key.
"""


def build_index(records):
    """Fit the fuzzy index (vectoriser + ANN structure) over a record set."""
    raise NotImplementedError


def query(index, record, top_k: int = 50):
    """Return up to `top_k` nearest entity_ids for a record."""
    raise NotImplementedError
