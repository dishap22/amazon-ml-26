"""Conservative, country-aware address normalisation.

The raw address is retained and parsed into multiple comparison fields.
Country-specific rules are selected only for known countries; every unknown
country receives the safe generic normalisation instead of being rejected.

Comma-chunks are shuffled in ~20% of records, so components are identified by
content rather than position. Lookup tables live in `vocabulary.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

from .vocabulary import (
    APOSTROPHES,
    EMBEDDED_PLACEHOLDER_TOKENS,
    GENERIC_STREET_WORDS,
    INDIA_STATE_ALIASES,
    INDIA_WORDS,
    PLACEHOLDERS,
    STREET_ABBREVIATIONS,
    UNIT_DESIGNATORS,
    US_DIRECTIONALS,
    US_STATE_ALIASES,
    strip_latin_accents,
)

# Digit look-alike repair ("0/1/3/5/6" -> "o/l/e/s/g") deliberately does NOT
# run here; it lives only in normalize_names.py. Measured over 18.5M address
# tokens it rewrote 17,887, and ~23 of a random 25 were legitimate identifiers
# being destroyed ("pkt6"->"pktg", "6bis"->"gbis"). The same scan on business
# names was ~24 of 25 genuine. See docs/preprocessing.md.

_HOUSE_NUMBER_RE = re.compile(
    r"(?<![\w])(\d+[a-z]?(?:\s*[-/]\s*\d+[a-z]?)*)(?![\w])",
    re.IGNORECASE,
)
_PREMISE_NUMBER_RE = re.compile(
    r"\b(?:h(?:ouse)?\s*no|door\s*no|plot\s*no|flat\s*no|"
    r"shop\s*no|gala\s*no)\s*[:.-]?\s*"
    r"(\d+[a-z]?(?:\s*[-/]\s*\d+[a-z]?)*)",
    re.IGNORECASE,
)
# Bare "fl" stays in: on US Source 1 it marks a floor ~21,900 times against
# ~2,100 uses as the Florida code. The "Miami, FL 33101" collision is undone
# afterwards instead — see the postal-code check in normalize_address_parts.
_UNIT_RE = re.compile(
    r"(?:(?<!#)#(?!#)|\b(?:apt|apartment|ste|suite|unit|fl|flr|floor|rm|room)\b)"
    r"\s*[:.-]?\s*([a-z0-9-]+)",
    re.IGNORECASE,
)
_PO_BOX_RE = re.compile(
    r"\bp\s*\.?\s*o\s*\.?\s*box\s*[:.-]?\s*([a-z0-9-]+)",
    re.IGNORECASE,
)
# A house number is digits with at most one trailing letter ("1014", "105a").
# Ordinals ("2nd", "11th") always end in two letters, so this separates them
# without an explicit blocklist.
_HOUSE_NUMBER_TOKEN_RE = re.compile(r"^\d+[a-z]?$", re.IGNORECASE)
_UNIT_WORD_RE = re.compile(
    r"\b(?:" + "|".join(sorted(UNIT_DESIGNATORS, key=len, reverse=True)) + r")\b"
)
# "n/a" embedded next to real text ("N/A Suite 2") splits into the two
# one-letter tokens "n"/"a" once punctuation is cleaned, too collision-prone
# to strip as bare tokens (a real directional "N" or unit letter "A" would
# also match). The literal separator - a slash or dot - is what makes this
# safe to catch: an address never coincidentally puts one between N and A.
_EMBEDDED_NA_RE = re.compile(r"\bn\s*[./]\s*a\b", re.IGNORECASE)


@dataclass(frozen=True)
class NormalizedAddress:
    """Non-destructive address views for blocking and pairwise features."""

    raw: str
    address_norm: str
    country: str
    house_number: str
    unit: str
    po_box: str
    city: str
    state: str
    postal_code: str
    tokens: tuple[str, ...]
    address_missing: bool


def _clean_component(component: str) -> str:
    text = strip_latin_accents(component).casefold().strip()
    text = text.replace("&", " and ")
    for mark in APOSTROPHES:
        text = text.replace(mark, "")
    return " ".join(
        "".join(
            char
            if char.isalnum() or unicodedata.category(char).startswith("M")
            else " "
            for char in text
        ).split()
    )


def _country_key(country: str | None) -> str:
    if not country:
        return ""
    key = country.strip().casefold()
    if key in {"us", "usa", "united states", "united states of america"}:
        return "US"
    if key in {"in", "india"}:
        return "India"
    return country.strip()


def _normalise_component_tokens(
    component: str,
    country: str,
    is_street_component: bool = False,
) -> list[str]:
    component = _EMBEDDED_NA_RE.sub(" ", component)
    tokens = _clean_component(component).split()
    tokens = [token for token in tokens if token not in EMBEDDED_PLACEHOLDER_TOKENS]
    if not tokens:
        return []

    # Tracked before expansion so the ambiguous suffix map below never turns a
    # real "Saint" into "Street", even inside the street component.
    saint_indices = {index for index, token in enumerate(tokens) if token == "saint"}
    tokens = [UNIT_DESIGNATORS.get(token, token) for token in tokens]
    tokens = ["st" if token == "saint" else token for token in tokens]
    tokens = [GENERIC_STREET_WORDS.get(token, token) for token in tokens]
    if country == "US":
        # Directionals and the ambiguous suffix map fire only inside the
        # house-number/street chunk, which is what keeps "St Louis" and
        # "Unit E" intact without a special case per bug.
        if is_street_component:
            tokens = [US_DIRECTIONALS.get(token, token) for token in tokens]
            suffix_index = len(tokens) - 1
            if tokens[-1] in US_DIRECTIONALS.values():
                suffix_index -= 1
            if suffix_index > 0 and suffix_index not in saint_indices:
                tokens[suffix_index] = STREET_ABBREVIATIONS.get(
                    tokens[suffix_index],
                    tokens[suffix_index],
                )
    elif country == "India":
        tokens = [INDIA_WORDS.get(token, token) for token in tokens]
    return tokens


def _resolved_components(
    address: str,
    country: str,
) -> tuple[list[str], list[str], str, int | None, frozenset[int]]:
    """Return (surface, normalised, state, state_index, digit_leading), aligned.

    State is read off the surface forms, before the abbreviation maps run:
    those rewrite "fl" to "floor" and "ne" to "northeast", which destroyed the
    state for every Florida and Nebraska record (6,406 US Source 1 rows). The
    state component is then left in surface form so the code survives into
    `address_norm` and the token view.

    `digit_leading` marks components starting with a house-number-like token,
    used to scope the US-only maps and to pick the city by elimination.
    """
    surface: list[str] = []
    raw_kept: list[str] = []
    for raw_component in address.split(","):
        cleaned = _clean_component(raw_component)
        if cleaned in PLACEHOLDERS:
            continue
        surface.append(cleaned)
        raw_kept.append(raw_component)

    if not surface:
        return [], [], "", None, frozenset()

    state, state_index = _extract_state(surface, country)
    digit_leading = frozenset(
        index
        for index, component in enumerate(surface)
        if index != state_index
        and _HOUSE_NUMBER_TOKEN_RE.match(component.split(" ", 1)[0])
    )
    # Two genuine house-number chunks are very rare, so the first is the
    # street component the US-only maps are scoped to.
    street_index = min(digit_leading) if country == "US" and digit_leading else None

    normalised = [
        " ".join(
            _normalise_component_tokens(raw, country, is_street_component=index == street_index)
        )
        for index, raw in enumerate(raw_kept)
    ]
    if state_index is not None:
        normalised[state_index] = surface[state_index]
    return surface, normalised, state, state_index, digit_leading


def _components(address: str, country: str) -> list[str]:
    return _resolved_components(address, country)[1]


def normalize_address(address: str, country: str | None = None) -> str:
    """Return a canonical full address without discarding components.

    Known countries select their own abbreviation rules. Unknown countries
    receive generic Unicode/case/punctuation/whitespace normalisation.
    """
    if not isinstance(address, str):
        raise TypeError("address must be a string")
    return " ".join(_components(address, _country_key(country)))


def extract_postal_code(address: str, country: str | None = None) -> str | None:
    """Extract a country-valid postal code, or ``None`` when not trustworthy."""
    if not isinstance(address, str):
        raise TypeError("address must be a string")
    country_key = _country_key(country)
    if country_key == "US":
        match = re.search(r"(?<!\d)(\d{5}(?:-\d{4})?)(?!\d)", address)
    elif country_key == "India":
        match = re.search(r"(?<!\d)([1-9]\d{5})(?!\d)", address)
    else:
        # A generic 4-6 digit pattern is too easily confused with a house
        # number, so unknown countries pass through without guessing.
        return None
    return match.group(1) if match else None


def address_tokens(address: str, country: str | None = None) -> list[str]:
    """Tokenise a canonical address with country-specific normalisation."""
    return normalize_address(address, country).split()


def _extract_state(components: list[str], country: str) -> tuple[str, int | None]:
    aliases = (
        US_STATE_ALIASES
        if country == "US"
        else INDIA_STATE_ALIASES
        if country == "India"
        else {}
    )
    # Postal order puts the state toward the right. Where several components
    # look state-like, the rightmost is far more reliable ("... Ka, Mumbai,
    # Maharashtra"); a lone state-first component is still found.
    for index in range(len(components) - 1, -1, -1):
        component = components[index]
        candidates = [component]
        if country == "US":
            candidates.append(re.sub(r"\s+\d{5}(?:\s+\d{4})?$", "", component))
        elif country == "India":
            candidates.append(re.sub(r"\s+[1-9]\d{5}$", "", component))
        for candidate in candidates:
            if candidate in aliases:
                return aliases[candidate], index
    return "", None


def _extract_city(
    components: list[str],
    state_index: int | None,
    digit_leading: frozenset[int],
) -> str:
    if not components:
        return ""
    # By content: the city is whatever is not the house-number chunk, the
    # state, or a unit/premise chunk — which survives the shuffle and needs
    # no country-specific vocabulary at all (`digit_leading` and the unit-word
    # check are content tests, not per-country lookups). Trusted only when
    # exactly one component qualifies.
    candidates = [
        index
        for index, component in enumerate(components)
        if index != state_index
        and index not in digit_leading
        and not _UNIT_WORD_RE.search(component)
    ]
    if len(candidates) == 1:
        city = components[candidates[0]]
    elif state_index is None:
        # No resolved state to anchor a positional guess against, and more
        # than one (or zero) content candidates left - for a country with no
        # state/region dictionary this is genuinely ambiguous (e.g. a French
        # address usually leaves both city and région as candidates). Guessing
        # by position here would just reintroduce the same shuffle-fragility
        # already fixed above, with no anchor to justify it. Leave it unknown.
        return ""
    elif state_index > 0:
        # A known country's state IS a reliable anchor, so its immediate
        # neighbour is still a reasonable fallback guess when content alone
        # left more than one candidate (e.g. India's multi-chunk addresses).
        city = components[state_index - 1]
    elif len(components) > 1:
        city = components[1]
    else:
        return ""
    city = re.sub(r"^city of\s+|\s+city$", "", city).strip()
    if re.search(r"\b(?:unit|suite|apartment|floor|room)\b|\d", city):
        return ""
    return city


def normalize_address_parts(
    address: str,
    country: str | None = None,
) -> NormalizedAddress:
    """Build structured address views while retaining the untouched input."""
    if not isinstance(address, str):
        raise TypeError("address must be a string")
    country_key = _country_key(country)
    _surface, components, state, state_index, digit_leading = _resolved_components(
        address, country_key
    )
    normalized = " ".join(components)

    premise_match = _PREMISE_NUMBER_RE.search(address)
    number_match = premise_match or _HOUSE_NUMBER_RE.search(address)
    house_number = (
        re.sub(r"\s+", "", number_match.group(1)).lstrip("0") or "0"
        if number_match
        else ""
    )
    unit_match = _UNIT_RE.search(address)
    po_box_match = _PO_BOX_RE.search(address)
    postal_code = extract_postal_code(address, country_key) or ""

    # A unit equal to the postal code means the marker was a state code next
    # to a ZIP ("Miami, FL 33101"), not a unit.
    unit = unit_match.group(1).casefold() if unit_match else ""
    if unit and unit == postal_code:
        unit = ""

    return NormalizedAddress(
        raw=address,
        address_norm=normalized,
        country=country_key,
        house_number=house_number,
        unit=unit,
        po_box=po_box_match.group(1).casefold() if po_box_match else "",
        city=_extract_city(components, state_index, digit_leading),
        state=state,
        postal_code=postal_code,
        tokens=tuple(normalized.split()),
        address_missing=not normalized,
    )
