"""Conservative business-name normalisation.

The full normalised name and its legal suffix are deliberately retained.
Suffix-stripped names are useful as an additional comparison field, but are
not safe identifiers: many distinct Source 1 entities share the same core
name.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


# Map a canonical suffix token to observed surface forms. Punctuation is
# removed before this map is applied, so dotted forms such as "Inc." and
# "L.L.C." do not need separate entries.
LEGAL_SUFFIXES: dict[str, set[str]] = {
    "company": {"co", "company"},
    "corporation": {"corp", "corporation"},
    "incorporated": {"inc", "incorporated"},
    "limited": {"ltd", "limited"},
    "private": {"pvt", "private"},
    "llc": {"llc"},
    "llp": {"llp"},
    "lp": {"lp"},
    "pc": {"pc"},
    "plc": {"plc"},
    "pllc": {"pllc"},
    "opc": {"opc"},
}

_SUFFIX_LOOKUP = {
    surface: canonical
    for canonical, surfaces in LEGAL_SUFFIXES.items()
    for surface in surfaces
}
# "co" also means "co-op". Canonicalise it only when trailing; every other
# legal token is unambiguous enough to canonicalise in any position.
_AMBIGUOUS_SUFFIXES = {"co"}
_LOOKALIKE_DIGITS = str.maketrans({"0": "o", "1": "l", "3": "e", "5": "s", "6": "g"})

# Punctuation removal turns dotted legal acronyms into separate one-letter
# tokens. Collapse only known legal forms, not arbitrary initials.
_DOTTED_LEGAL_FORMS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("p", "l", "l", "c"), "pllc"),
    (("l", "l", "c"), "llc"),
    (("l", "l", "p"), "llp"),
    (("p", "l", "c"), "plc"),
    (("o", "p", "c"), "opc"),
    (("p", "v", "t"), "private"),
)

_TRAILING_ID_RE = re.compile(r"(?:#\s*\d+|\s+-\s*\d{4,})\s*$")
_DBA_MARKER_RE = re.compile(
    r"\b(?:d\s*/?\s*b\s*/?\s*a|f\s*/?\s*k\s*/?\s*a|"
    r"a\s*/?\s*k\s*/?\s*a|formerly|trading\s+as|t\s*/\s*a)\b",
    re.IGNORECASE,
)
_DOMAIN_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?([^\s/]+?)"
    r"\.(?:com|in|org|net|co)(?:\.[a-z]{2})?(?:/.*)?$",
    re.IGNORECASE,
)

_SCRIPT_RANGES: tuple[tuple[str, int, int], ...] = (
    ("devanagari", 0x0900, 0x097F),
    ("bengali", 0x0980, 0x09FF),
    ("gujarati", 0x0A80, 0x0AFF),
    ("tamil", 0x0B80, 0x0BFF),
    ("telugu", 0x0C00, 0x0C7F),
    ("kannada", 0x0C80, 0x0CFF),
    ("malayalam", 0x0D00, 0x0D7F),
)


@dataclass(frozen=True)
class NormalizedName:
    """Multiple non-destructive views of one business name."""

    name_norm: str
    name_core: str
    legal_suffix: str
    name_glued: str
    name_variants: tuple[str, ...]
    script: str
    is_website: bool


def _strip_latin_accents(text: str) -> str:
    """Remove accents from Latin letters without damaging Indic vowel marks."""
    output: list[str] = []
    for char in text:
        decomposed = unicodedata.normalize("NFKD", char)
        base = decomposed[0] if decomposed else char
        if base.isascii() and base.isalpha():
            output.extend(c for c in decomposed if not unicodedata.combining(c))
        else:
            output.append(char)
    return "".join(output)


def _collapse_legal_acronyms(tokens: list[str]) -> list[str]:
    output: list[str] = []
    index = 0
    while index < len(tokens):
        for parts, replacement in _DOTTED_LEGAL_FORMS:
            if tuple(tokens[index:index + len(parts)]) == parts:
                output.append(replacement)
                index += len(parts)
                break
        else:
            output.append(tokens[index])
            index += 1
    return output


def _repair_letter_digits(token: str) -> str:
    """Repair digits embedded in a word, never a number or ordinal."""
    if (
        len(token) < 4
        or token.isdigit()
        or not any(character.isalpha() for character in token)
        or any(character.isdigit() and character not in "01356" for character in token)
    ):
        return token
    return token.translate(_LOOKALIKE_DIGITS)


def _canonicalize_suffix_tokens(tokens: list[str]) -> list[str]:
    """Canonicalise legal-word variants without removing injected middle words."""
    output = [_repair_letter_digits(token) for token in tokens]
    output = ["st" if token == "saint" else token for token in output]
    for index, token in enumerate(output):
        if token in _AMBIGUOUS_SUFFIXES and index != len(output) - 1:
            continue
        output[index] = _SUFFIX_LOOKUP.get(token, token)
    return output


def normalize_name(name: str) -> str:
    """Return the canonical *full* name, including its legal suffix.

    This function performs only deterministic, low-risk transformations.
    Typos, word-order changes and Indic-to-Latin transliteration belong in
    separate variants or similarity features rather than this canonical form.
    """
    if not isinstance(name, str):
        raise TypeError("name must be a string")

    text = _TRAILING_ID_RE.sub("", name.strip())
    text = _strip_latin_accents(text).casefold()
    text = text.replace("&", " and ")
    # Indic vowel signs and viramas are Unicode marks rather than letters.
    # Preserve them; treating every non-alphanumeric character as punctuation
    # would silently corrupt names such as "आदित्य".
    tokens = "".join(
        char
        if char.isalnum() or unicodedata.category(char).startswith("M")
        else " "
        for char in text
    ).split()
    tokens = _collapse_legal_acronyms(tokens)
    tokens = _canonicalize_suffix_tokens(tokens)
    return " ".join(tokens)


def _split_suffix(normalized_name: str) -> tuple[str, str]:
    tokens = normalized_name.split()
    suffix: list[str] = []
    while tokens and tokens[-1] in LEGAL_SUFFIXES:
        suffix.append(tokens.pop())
    suffix.reverse()
    return " ".join(tokens), " ".join(suffix)


def strip_legal_suffix(name: str) -> str:
    """Return a suffix-stripped comparison view of ``name``.

    Only consecutive recognised tokens at the end are removed. Words inside a
    name are untouched. Callers must retain the full name and suffix too; this
    lossy result must never be treated as a unique entity key.
    """
    core, _ = _split_suffix(normalize_name(name))
    return core


def name_tokens(name: str) -> list[str]:
    """Tokenise the canonical full name, preserving the legal suffix."""
    return normalize_name(name).split()


def detect_script(name: str) -> str:
    """Classify the scripts present in ``name`` for downstream features."""
    scripts: set[str] = set()
    if any(char.isascii() and char.isalpha() for char in name):
        scripts.add("latin")
    for char in name:
        codepoint = ord(char)
        for script, start, end in _SCRIPT_RANGES:
            if start <= codepoint <= end and char.isalpha():
                scripts.add(script)
                break
    if not scripts:
        return "unknown"
    if len(scripts) > 1:
        return "mixed"
    return next(iter(scripts))


def normalize_name_parts(name: str) -> NormalizedName:
    """Build full, core, suffix, website and DBA views without losing data."""
    normalized = normalize_name(name)
    core, suffix = _split_suffix(normalized)

    website_match = _DOMAIN_RE.fullmatch(name.strip())
    if website_match:
        website_core = normalize_name(website_match.group(1))
        glued = "".join(strip_legal_suffix(website_core).split())
    else:
        glued = "".join(core.split())

    variants = tuple(
        dict.fromkeys(
            normalized_variant
            for part in _DBA_MARKER_RE.split(name)
            if (normalized_variant := normalize_name(part))
        )
    )
    if not variants:
        variants = (normalized,)

    return NormalizedName(
        name_norm=normalized,
        name_core=core,
        legal_suffix=suffix,
        name_glued=glued,
        name_variants=variants,
        script=detect_script(name),
        is_website=website_match is not None,
    )
