"""Conservative, country-aware address normalisation.

The raw address is retained and parsed into multiple comparison fields.
Country-specific rules are selected only for known countries; every unknown
country receives the safe generic normalisation instead of being rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


# Canonical forms are expanded words. The mappings are applied only for the
# relevant country and, for ambiguous US suffixes such as "st" and "dr", only
# near the end of a comma-delimited street component.
STREET_ABBREVIATIONS: dict[str, str] = {
    "ave": "avenue",
    "blvd": "boulevard",
    "cir": "circle",
    "ct": "court",
    "dr": "drive",
    "hwy": "highway",
    "ln": "lane",
    "pkwy": "parkway",
    "pl": "place",
    "rd": "road",
    "rte": "route",
    "st": "street",
    "ter": "terrace",
    "trl": "trail",
}

_US_DIRECTIONALS = {
    "n": "north",
    "s": "south",
    "e": "east",
    "w": "west",
    "ne": "northeast",
    "nw": "northwest",
    "se": "southeast",
    "sw": "southwest",
}
_UNIT_DESIGNATORS = {
    "apt": "apartment",
    "apartment": "apartment",
    "bldg": "building",
    "building": "building",
    "fl": "floor",
    "floor": "floor",
    "rm": "room",
    "room": "room",
    "ste": "suite",
    "suite": "suite",
    "unit": "unit",
}
_PLACEHOLDERS = {"", "-", "n a", "na", "nan", "none", "null"}

# Full-name/code pairs observed directly in matched training records. Internet
# sources informed the parsing method, not the vocabulary used by the model.
_US_STATES = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
    "california": "CA", "colorado": "CO", "connecticut": "CT",
    "delaware": "DE", "district of columbia": "DC", "florida": "FL",
    "georgia": "GA", "idaho": "ID", "illinois": "IL",
    "indiana": "IN", "iowa": "IA", "kansas": "KS", "kentucky": "KY",
    "louisiana": "LA", "maine": "ME", "maryland": "MD",
    "massachusetts": "MA", "minnesota": "MN", "missouri": "MO",
    "montana": "MT", "nebraska": "NE", "new mexico": "NM",
    "new york": "NY",
    "north carolina": "NC", "north dakota": "ND", "ohio": "OH",
    "oklahoma": "OK", "oregon": "OR", "pennsylvania": "PA",
    "rhode island": "RI", "south carolina": "SC", "south dakota": "SD",
    "tennessee": "TN", "texas": "TX", "utah": "UT", "vermont": "VT",
    "virginia": "VA", "washington": "WA", "west virginia": "WV",
    "wisconsin": "WI", "wyoming": "WY",
}
_US_STATE_ALIASES = {
    **_US_STATES,
    **{code.casefold(): code for code in _US_STATES.values()},
    "washington dc": "DC",
}

# States observed in Source 1, plus their codes and native-script forms found
# in matched Source 2/3 training records. Orissa is retained as an alias for
# the current name Odisha because both occur in the supplied data.
_INDIA_STATE_ALIASES = {
    "andhra pradesh": "AP", "ap": "AP", "ఆంధ్రప్రదేశ్": "AP",
    "bihar": "BR", "br": "BR", "बिहार": "BR",
    "delhi": "DL", "dl": "DL", "दिल्ली": "DL",
    "gujarat": "GJ", "gj": "GJ", "ગુજરાત": "GJ",
    "haryana": "HR", "hr": "HR", "हरियाणा": "HR",
    "karnataka": "KA", "ka": "KA", "ಕರ್ನಾಟಕ": "KA",
    "kerala": "KL", "keralam": "KL", "kl": "KL", "കേരളം": "KL",
    "madhya pradesh": "MP", "mp": "MP", "मध्य प्रदेश": "MP",
    "maharashtra": "MH", "mh": "MH", "महाराष्ट्र": "MH",
    "odisha": "OD", "orissa": "OD", "od": "OD", "or": "OD", "ଓଡ଼ିଶା": "OD",
    "punjab": "PB", "pb": "PB", "ਪੰਜਾਬ": "PB",
    "rajasthan": "RJ", "rj": "RJ", "राजस्थान": "RJ",
    "tamil nadu": "TN", "tn": "TN", "தமிழ்நாடு": "TN",
    "telangana": "TG", "tg": "TG", "తెలంగాణ": "TG",
    "uttar pradesh": "UP", "up": "UP", "उत्तर प्रदेश": "UP",
    "west bengal": "WB", "wb": "WB", "পশ্চিমবঙ্গ": "WB",
}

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
_UNIT_RE = re.compile(
    r"(?:(?<!#)#(?!#)|\b(?:apt|apartment|ste|suite|unit|fl|floor|rm|room)\b)"
    r"\s*[:.-]?\s*([a-z0-9-]+)",
    re.IGNORECASE,
)
_PO_BOX_RE = re.compile(
    r"\bp\s*\.?\s*o\s*\.?\s*box\s*[:.-]?\s*([a-z0-9-]+)",
    re.IGNORECASE,
)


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


def _strip_latin_accents(text: str) -> str:
    output: list[str] = []
    for char in text:
        decomposed = unicodedata.normalize("NFKD", char)
        base = decomposed[0] if decomposed else char
        if base.isascii() and base.isalpha():
            output.extend(c for c in decomposed if not unicodedata.combining(c))
        else:
            output.append(char)
    return "".join(output)


def _clean_component(component: str) -> str:
    text = _strip_latin_accents(component).casefold().strip()
    text = text.replace("&", " and ")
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


def _repair_letter_digits(token: str) -> str:
    if (
        len(token) < 4
        or not any(character.isalpha() for character in token)
        or any(character.isdigit() and character not in "01356" for character in token)
    ):
        return token
    return token.translate(str.maketrans({"0": "o", "1": "l", "3": "e", "5": "s", "6": "g"}))


def _normalise_component_tokens(component: str, country: str) -> list[str]:
    tokens = [_repair_letter_digits(token) for token in _clean_component(component).split()]
    if not tokens:
        return []

    tokens = [_UNIT_DESIGNATORS.get(token, token) for token in tokens]
    tokens = ["st" if token == "saint" else token for token in tokens]
    if country == "US":
        tokens = [_US_DIRECTIONALS.get(token, token) for token in tokens]
        # USPS street suffixes occur at the right side of the delivery line.
        # Restricting the map avoids changing a city such as "St Louis".
        suffix_index = len(tokens) - 1
        if tokens[-1] in _US_DIRECTIONALS.values():
            suffix_index -= 1
        if suffix_index > 0:
            tokens[suffix_index] = STREET_ABBREVIATIONS.get(
                tokens[suffix_index],
                tokens[suffix_index],
            )
    elif country == "India":
        # Landmark words stay in the text. Only stable abbreviations are expanded.
        india_words = {
            "rd": "road",
            "nr": "near",
            "opp": "opposite",
            "op": "opposite",
            "bldg": "building",
        }
        tokens = [india_words.get(token, token) for token in tokens]
    return tokens


def _components(address: str, country: str) -> list[str]:
    output: list[str] = []
    for raw_component in address.split(","):
        if _clean_component(raw_component) in _PLACEHOLDERS:
            continue
        cleaned = " ".join(_normalise_component_tokens(raw_component, country))
        if cleaned:
            output.append(cleaned)
    return output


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
        # number. Unknown countries pass through safely without guessing.
        return None
    return match.group(1) if match else None


def address_tokens(address: str, country: str | None = None) -> list[str]:
    """Tokenise a canonical address with country-specific normalisation."""
    return normalize_address(address, country).split()


def _extract_state(components: list[str], country: str) -> tuple[str, int | None]:
    aliases = (
        _US_STATE_ALIASES
        if country == "US"
        else _INDIA_STATE_ALIASES
        if country == "India"
        else {}
    )
    # Postal formats normally place the state toward the right. Some noisy
    # records put it first, but in records with multiple state-like components
    # the rightmost one is much more reliable (for example "... Ka, Mumbai,
    # Maharashtra").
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


def _extract_city(components: list[str], state_index: int | None) -> str:
    if state_index is None or not components:
        return ""
    if state_index > 0:
        city = components[state_index - 1]
    elif len(components) > 1:
        city = components[1]
    else:
        return ""
    city = re.sub(r"^city of\s+|\s+city$", "", city).strip()
    # Do not label obvious unit/premise components as cities.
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
    components = _components(address, country_key)
    normalized = " ".join(components)
    state, state_index = _extract_state(components, country_key)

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

    return NormalizedAddress(
        raw=address,
        address_norm=normalized,
        country=country_key,
        house_number=house_number,
        unit=unit_match.group(1).casefold() if unit_match else "",
        po_box=po_box_match.group(1).casefold() if po_box_match else "",
        city=_extract_city(components, state_index),
        state=state,
        postal_code=postal_code,
        tokens=tuple(normalized.split()),
        address_missing=not normalized,
    )
