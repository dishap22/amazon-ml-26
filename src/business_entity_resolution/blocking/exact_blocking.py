"""Exact blocking: group records by an exactly-matching key.

Cheap and high precision, low recall on its own. Typical keys: normalised
name, (postal code, first name token), (country, name token sorted).
"""


def build_block_key(record: dict, strategy: str) -> str | None:
    """Build one blocking key for a record, or None if the key is unavailable."""
    raise NotImplementedError


def build_blocks(records, strategy: str) -> dict[str, list[str]]:
    """Map block key -> list of entity_ids sharing that key."""
    raise NotImplementedError
