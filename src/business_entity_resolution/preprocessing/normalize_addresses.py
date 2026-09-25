"""Address normalisation.

Handles the address noise described in the problem statement: abbreviations
(Rd/Road, St/Street), missing components (no PIN, no state), landmark-based
references ("Near SBI ATM"), municipal numbering and component reordering.

`country` is an OPEN set of labels. Train covers US and India; test also
contains France. Do not hard-code the pipeline to {US, India}.
"""

STREET_ABBREVIATIONS: dict[str, str] = {
    # "rd": "road", "st": "street", ...
}


def normalize_address(address: str, country: str | None = None) -> str:
    """Return a canonical form of `address`.

    `country` may steer country-specific rules but must never be used to
    exclude a record — unseen country labels must still pass through.
    """
    raise NotImplementedError


def extract_postal_code(address: str, country: str | None = None) -> str | None:
    """Pull a postal/PIN/ZIP code out of the address, or None if absent."""
    raise NotImplementedError


def address_tokens(address: str) -> list[str]:
    """Tokenise a normalised address into comparison tokens."""
    raise NotImplementedError
