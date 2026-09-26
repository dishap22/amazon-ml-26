"""Lookup tables shared by the name and address normalisers.

Data only, plus the one text primitive both modules need. Every table was
built from forms observed in the training data; external sources informed the
parsing method, never the vocabulary itself (see the fair-play rule in
docs/task.md).
"""

from __future__ import annotations

import unicodedata

APOSTROPHES = "'‘’ʼ´`"


def strip_latin_accents(text: str) -> str:
    """Fold accents on Latin letters, leaving Indic vowel marks intact."""
    output: list[str] = []
    for char in text:
        decomposed = unicodedata.normalize("NFKD", char)
        base = decomposed[0] if decomposed else char
        if base.isascii() and base.isalpha():
            output.extend(c for c in decomposed if not unicodedata.combining(c))
        else:
            output.append(char)
    return "".join(output)


# --------------------------------------------------------------------------
# NAMES
# --------------------------------------------------------------------------

# Canonical suffix -> observed surface forms. Punctuation is stripped before
# this map runs, so "Inc." and "L.L.C." need no separate entries.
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

SUFFIX_LOOKUP = {
    surface: canonical
    for canonical, surfaces in LEGAL_SUFFIXES.items()
    for surface in surfaces
}

# "co" also means "co-op", so it is canonicalised only when trailing.
AMBIGUOUS_SUFFIXES = {"co"}

# Stripping a suffix can strand a connective ("Smith & Co" -> "smith and").
TRAILING_CONNECTIVES = {"and"}

LOOKALIKE_DIGITS = str.maketrans({"0": "o", "1": "l", "3": "e", "5": "s", "6": "g"})

# Punctuation removal splits dotted acronyms into one-letter tokens. Collapse
# known legal forms only, never arbitrary initials.
DOTTED_LEGAL_FORMS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("p", "l", "l", "c"), "pllc"),
    (("l", "l", "c"), "llc"),
    (("l", "l", "p"), "llp"),
    (("p", "l", "c"), "plc"),
    (("o", "p", "c"), "opc"),
    (("p", "v", "t"), "private"),
)

# --------------------------------------------------------------------------
# SCRIPTS
# --------------------------------------------------------------------------

SCRIPT_RANGES: tuple[tuple[str, int, int], ...] = (
    ("devanagari", 0x0900, 0x097F),
    ("bengali", 0x0980, 0x09FF),
    ("gurmukhi", 0x0A00, 0x0A7F),
    ("gujarati", 0x0A80, 0x0AFF),
    ("odia", 0x0B00, 0x0B7F),
    ("tamil", 0x0B80, 0x0BFF),
    ("telugu", 0x0C00, 0x0C7F),
    ("kannada", 0x0C80, 0x0CFF),
    ("malayalam", 0x0D00, 0x0D7F),
)


# --------------------------------------------------------------------------
# DEVANAGRI SKELETON
# --------------------------------------------------------------------------

# Comparing Devanagari consonants to their Latin lookalikes
DEVANAGARI_CONSONANT_SOUNDS: dict[str, str] = {
    "क": "k", "ख": "k", "ग": "g", "घ": "g", "ङ": "n",
    "च": "c", "छ": "c", "ज": "j", "झ": "j", "ञ": "n",
    "ट": "t", "ठ": "t", "ड": "d", "ढ": "d", "ण": "n",
    "त": "t", "थ": "t", "द": "d", "ध": "d", "न": "n", "ऩ": "n",
    "प": "p", "फ": "p", "ब": "b", "भ": "b", "म": "m",
    "य": "y", "र": "r", "ऱ": "r", "ल": "l", "ळ": "l", "ऴ": "l",
    "व": "v", "श": "s", "ष": "s", "स": "s", "ह": "h",
    # Nukta forms (base consonant + a dot, for sounds borrowed from
    # Persian/Arabic/English): mapped to the same sound as their base letter.
    "क़": "k", "ख़": "k", "ग़": "g", "ज़": "j", "ड़": "d", "ढ़": "d", "फ़": "p", "य़": "y",
}

# Nasalisation marks - real consonant-like sounds, not vowels, so they still
# contribute to the skeleton (approximated as "n").
DEVANAGARI_NASAL_MARKS = {"ं", "ँ"}

# Dependent vowel signs removed from the skeleton, but still need to be stripped from the name for
# the core and glued forms. The independent vowels are not used in the skeleton
DEVANAGARI_VOWEL_MARKS = set(
    "ऀँऺऻािीुूृॄॅ"
    "ॆेैॉॊोौ्ॎॏ"
    "अआइईउऊऋॠऌॡऍऎएऐऑऒओऔः"
)

# --------------------------------------------------------------------------
# ADDRESSES
# --------------------------------------------------------------------------

# Street types with no other meaning, so they expand for every country.
# Excluded as genuinely ambiguous: "st" (Saint), "dr" (Doctor, common in
# India), "ct" (Connecticut code), "pl", "r" (Rue), "all" (Allée).
GENERIC_STREET_WORDS: dict[str, str] = {
    "av": "avenue",
    "ave": "avenue",
    "bd": "boulevard",
    "blvd": "boulevard",
    "chem": "chemin",
    "cir": "circle",
    "hwy": "highway",
    "imp": "impasse",
    "ln": "lane",
    "pkwy": "parkway",
    "rd": "road",
    "rte": "route",
    "sq": "square",
    "ter": "terrace",
    "trl": "trail",
}

# The ambiguous remainder: expanded only at the end of a US street component,
# never mid-string and never on the generic path.
STREET_ABBREVIATIONS: dict[str, str] = {
    "ct": "court",
    "dr": "drive",
    "pl": "place",
    "st": "street",
}

US_DIRECTIONALS = {
    "n": "north",
    "s": "south",
    "e": "east",
    "w": "west",
    "ne": "northeast",
    "nw": "northwest",
    "se": "southeast",
    "sw": "southwest",
}

UNIT_DESIGNATORS = {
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

# Landmark words stay; only abbreviations no other map covers expand here.
INDIA_WORDS = {
    "nr": "near",
    "opp": "opposite",
    "op": "opposite",
}

# Whole comma-chunks dropped outright.
PLACEHOLDERS = {"", "-", "n a", "na", "nan", "none", "null"}
# Dropped when they sit alongside real text. "n a" is absent: split apart it
# is two one-letter tokens, too collision-prone to drop.
EMBEDDED_PLACEHOLDER_TOKENS = {"na", "nan", "none", "null"}

_US_STATES = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
    "california": "CA", "colorado": "CO", "connecticut": "CT",
    "delaware": "DE", "district of columbia": "DC", "florida": "FL",
    "georgia": "GA", "hawaii": "HI", "idaho": "ID", "illinois": "IL",
    "indiana": "IN", "iowa": "IA", "kansas": "KS", "kentucky": "KY",
    "louisiana": "LA", "maine": "ME", "maryland": "MD",
    "massachusetts": "MA", "michigan": "MI", "minnesota": "MN",
    "mississippi": "MS", "missouri": "MO",
    "montana": "MT", "nebraska": "NE", "nevada": "NV",
    "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM",
    "new york": "NY",
    "north carolina": "NC", "north dakota": "ND", "ohio": "OH",
    "oklahoma": "OK", "oregon": "OR", "pennsylvania": "PA",
    "rhode island": "RI", "south carolina": "SC", "south dakota": "SD",
    "tennessee": "TN", "texas": "TX", "utah": "UT", "vermont": "VT",
    "virginia": "VA", "washington": "WA", "west virginia": "WV",
    "wisconsin": "WI", "wyoming": "WY",
}

US_STATE_ALIASES = {
    **_US_STATES,
    **{code.casefold(): code for code in _US_STATES.values()},
    "washington dc": "DC",
}

# Full names, codes, and native-script forms. "orissa"/"or" are kept: both the
# historical and current names occur in the data.
INDIA_STATE_ALIASES = {
    "andhra pradesh": "AP", "ap": "AP", "ఆంధ్రప్రదేశ్": "AP",
    "arunachal pradesh": "AR", "ar": "AR", "अरुणाचल प्रदेश": "AR",
    "assam": "AS", "as": "AS", "অসম": "AS",
    "bihar": "BR", "br": "BR", "बिहार": "BR",
    "chhattisgarh": "CG", "cg": "CG", "छत्तीसगढ़": "CG",
    "delhi": "DL", "dl": "DL", "दिल्ली": "DL",
    "goa": "GA", "ga": "GA", "गोवा": "GA",
    "gujarat": "GJ", "gj": "GJ", "ગુજરાત": "GJ",
    "haryana": "HR", "hr": "HR", "हरियाणा": "HR",
    "himachal pradesh": "HP", "hp": "HP", "हिमाचल प्रदेश": "HP",
    "jharkhand": "JH", "jh": "JH", "झारखंड": "JH",
    "karnataka": "KA", "ka": "KA", "ಕರ್ನಾಟಕ": "KA",
    "kerala": "KL", "keralam": "KL", "kl": "KL", "കേരളം": "KL",
    "madhya pradesh": "MP", "mp": "MP", "मध्य प्रदेश": "MP",
    "maharashtra": "MH", "mh": "MH", "महाराष्ट्र": "MH",
    "manipur": "MN", "mn": "MN", "মণিপুর": "MN",
    "meghalaya": "ML", "ml": "ML", "मेघालय": "ML",
    "mizoram": "MZ", "mz": "MZ", "मिज़ोरम": "MZ",
    "nagaland": "NL", "nl": "NL", "नागालैंड": "NL",
    "odisha": "OD", "orissa": "OD", "od": "OD", "or": "OD", "ଓଡ଼ିଶା": "OD",
    "punjab": "PB", "pb": "PB", "ਪੰਜਾਬ": "PB",
    "rajasthan": "RJ", "rj": "RJ", "राजस्थान": "RJ",
    "sikkim": "SK", "sk": "SK", "सिक्किम": "SK",
    "tamil nadu": "TN", "tn": "TN", "தமிழ்நாடு": "TN",
    "telangana": "TG", "tg": "TG", "తెలంగాణ": "TG",
    "tripura": "TR", "tr": "TR", "ত্রিপুরা": "TR",
    "uttar pradesh": "UP", "up": "UP", "उत्तर प्रदेश": "UP",
    "uttarakhand": "UK", "uk": "UK", "उत्तराखंड": "UK",
    "west bengal": "WB", "wb": "WB", "পশ্চিমবঙ্গ": "WB",
}
