"""Conservative business-name normalisation.

The full normalised name and its legal suffix are deliberately retained.
Suffix-stripped names are useful as an additional comparison field, but are
not safe identifiers: many distinct Source 1 entities share the same core
name.

Lookup tables live in `vocabulary.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
import re
import unicodedata

from indic_transliteration import sanscript

from .vocabulary import (
    AMBIGUOUS_SUFFIXES,
    APOSTROPHES,
    DEVANAGARI_CONSONANT_SOUNDS,
    DEVANAGARI_NASAL_MARKS,
    DOTTED_LEGAL_FORMS,
    LEGAL_SUFFIXES,
    LOOKALIKE_DIGITS,
    SCRIPT_RANGES,
    SUFFIX_LOOKUP,
    TRAILING_CONNECTIVES,
    strip_latin_accents,
)

_LATIN_VOWELS = set("aeiou")

# Measured against real matched India pairs (train ground truth): these 6
# scripts scored 77-85% mean skeleton similarity through this library and are
# worth bridging. Devanagari is handled by the hand-built table above instead
# - it measured slightly better on our data (85% vs 81%) than routing it
# through here too. Tamil (46%) and Malayalam (60%) measured too unreliable
# to ship - left unbridged rather than guessed at.
_SANSCRIPT_SCHEME_MAP = {
    "bengali": sanscript.BENGALI,
    "gujarati": sanscript.GUJARATI,
    "gurmukhi": sanscript.GURMUKHI,
    "kannada": sanscript.KANNADA,
    "odia": sanscript.ORIYA,
    "telugu": sanscript.TELUGU,
}


def _char_script_bucket(char: str) -> str:
    if char.isascii() and char.isalpha():
        return "latin"
    if char.isdigit():
        return "digit"
    codepoint = ord(char)
    for script, start, end in SCRIPT_RANGES:
        if start <= codepoint <= end:
            return script
    return "other"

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
# Digits plus one or two trailing letters is an ordinal or unit code ("10th",
# "105a"), never leetspeak. A leading digit alone can't be the test: "5ervices"
# and "6roup" are among the most common genuine repairs.
_ORDINAL_OR_CODE_RE = re.compile(r"^\d+[a-z]{1,2}$")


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
    phonetic_skeleton: str


def _latin_run_skeleton(run: str) -> list[str]:
    return [char for char in run if char not in _LATIN_VOWELS]


def _devanagari_run_skeleton(run: str) -> list[str]:
    skeleton: list[str] = []
    for char in run:
        if char in DEVANAGARI_NASAL_MARKS:
            skeleton.append("n")
        elif char in DEVANAGARI_CONSONANT_SOUNDS:
            skeleton.append(DEVANAGARI_CONSONANT_SOUNDS[char])
    return skeleton


def _sanscript_run_skeleton(run: str, scheme: str) -> list[str]:
    try:
        romanized = sanscript.transliterate(run, scheme, sanscript.ITRANS)
    except Exception:
        # A malformed run must not fail a 12M-row batch job; contribute
        # nothing rather than guess.
        return []
    return [
        char
        for char in romanized.casefold()
        if char.isascii() and char.isalpha() and char not in _LATIN_VOWELS
    ]


def _phonetic_skeleton(normalized_name: str) -> str:
    """Script-blind consonant skeleton, to bridge differently-scripted
    spellings of the same name ("Global" and "ग्लोबल" both -> "glbl").

    Vowels carry the least reliable part of any transliteration, so every
    script drops them and keeps only consonant sounds - approximate on
    purpose, since this is an extra similarity signal to use alongside
    others, not a safe identifier. Devanagari uses a hand-built table
    (measured to outperform the library below on our own data); Bengali,
    Gujarati, Gurmukhi, Kannada, Odia and Telugu are romanised via
    `indic_transliteration` and then vowel-stripped the same way. Tamil,
    Malayalam and anything else measured too unreliable to bridge (see
    `_SANSCRIPT_SCHEME_MAP`) contribute nothing, so the result is "" rather
    than a guess. Works run-by-run, so a mixed-script name still gets a
    partial skeleton from whichever parts it can bridge.
    """
    skeleton: list[str] = []
    for bucket, chars in groupby(normalized_name, key=_char_script_bucket):
        run = "".join(chars)
        if bucket == "latin":
            skeleton.extend(_latin_run_skeleton(run))
        elif bucket == "digit":
            skeleton.append(run)
        elif bucket == "devanagari":
            skeleton.extend(_devanagari_run_skeleton(run))
        elif bucket in _SANSCRIPT_SCHEME_MAP:
            skeleton.extend(_sanscript_run_skeleton(run, _SANSCRIPT_SCHEME_MAP[bucket]))
    return "".join(skeleton)


def _collapse_legal_acronyms(tokens: list[str]) -> list[str]:
    output: list[str] = []
    index = 0
    while index < len(tokens):
        for parts, replacement in DOTTED_LEGAL_FORMS:
            if tuple(tokens[index:index + len(parts)]) == parts:
                output.append(replacement)
                index += len(parts)
                break
        else:
            output.append(tokens[index])
            index += 1
    return output


def _repair_letter_digits(token: str) -> str:
    """Repair digits embedded in a word, never a number, ordinal, or code."""
    if (
        len(token) < 4
        or token.isdigit()
        or not any(character.isalpha() for character in token)
        or any(character.isdigit() and character not in "01356" for character in token)
        or _ORDINAL_OR_CODE_RE.match(token)
    ):
        return token
    return token.translate(LOOKALIKE_DIGITS)


def _canonicalize_suffix_tokens(tokens: list[str]) -> list[str]:
    """Canonicalise legal-word variants without removing injected middle words."""
    output = [_repair_letter_digits(token) for token in tokens]
    output = ["st" if token == "saint" else token for token in output]
    for index, token in enumerate(output):
        if token in AMBIGUOUS_SUFFIXES and index != len(output) - 1:
            continue
        output[index] = SUFFIX_LOOKUP.get(token, token)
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
    text = strip_latin_accents(text).casefold()
    text = text.replace("&", " and ")
    # Deleted, not spaced out: "McDonald's" -> "mcdonalds", not "mcdonald s".
    for mark in APOSTROPHES:
        text = text.replace(mark, "")
    # Indic vowel signs and viramas are Unicode marks, not letters. Treating
    # every non-alphanumeric character as punctuation would corrupt "आदित्य".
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
    # Only fires once a suffix was removed, so "Miller and Sons" is untouched.
    # Folded into the suffix rather than discarded, so nothing is lost.
    while tokens and suffix and tokens[-1] in TRAILING_CONNECTIVES:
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
        for script, start, end in SCRIPT_RANGES:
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
        phonetic_skeleton=_phonetic_skeleton(normalized),
    )
