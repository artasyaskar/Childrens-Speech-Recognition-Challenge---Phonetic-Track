import re
import string
from unicodedata import normalize

# NOTE: This module must mirror the normalization rules used by the official metric.
# It is intentionally kept consistent with metric/score.py in the runtime repository.

VALID_IPA_CHARS = {
    " ",
    "b",
    "c",
    "d",
    "f",
    "g",
    "h",
    "j",
    "k",
    "l",
    "m",
    "n",
    "p",
    "r",
    "s",
    "t",
    "v",
    "w",
    "x",
    "z",
    "e",
    "i",
    "o",
    "u",
    "ɑ",
    "æ",
    "ɐ",
    "ɔ",
    "ə",
    "ɚ",
    "ɛ",
    "ɪ",
    "ʊ",
    "ʌ",
    "ç",
    "ð",
    "ŋ",
    "ɟ",
    "ɫ",
    "ɬ",
    "ɹ",
    "ɾ",
    "ʁ",
    "ʃ",
    "ʒ",
    "ʔ",
    "ʝ",
    "θ",
    "χ",
    "ʧ",
    "ʤ",
    "ː",
}

_NASAL_DECOMPOSE = {
    "ẽ": "e",
    "ĩ": "i",
    "õ": "o",
    "ũ": "u",
}

_DELETE_TIE_AND_STRESS = {
    ord("\u035c"): None,
    ord("\u0361"): None,
    ord("\u02c8"): None,
    ord("\u02cc"): None,
    ord("\u0303"): None,
}

_RHOTIC_TO_SCHWA_RHOTIC = {
    ord("ɝ"): "ɚ",
}

_PUNCT_DELETE = {c: None for c in string.punctuation}

_TRANSLATION = str.maketrans(
    {
        **_NASAL_DECOMPOSE,
        **_DELETE_TIE_AND_STRESS,
        **_RHOTIC_TO_SCHWA_RHOTIC,
        **_PUNCT_DELETE,
    }
)

_SPACE_RE = re.compile(r"\s+")


def normalize_ipa(s: str) -> str:
    s = normalize("NFC", s)
    s = s.translate(_TRANSLATION)
    s = s.replace("tʃ", "ʧ").replace("dʒ", "ʤ")
    s = _SPACE_RE.sub(" ", s).strip()
    return s


def validate_ipa_characters(s: str, raise_error: bool = True) -> bool:
    s = normalize_ipa(s)
    invalid_chars = {c for c in s if c not in VALID_IPA_CHARS}
    if invalid_chars and raise_error:
        raise ValueError("Invalid IPA characters found: " + ", ".join([f"'{c}'" for c in sorted(invalid_chars)]))
    return not invalid_chars


def force_valid_ipa(s: str) -> str:
    s = normalize_ipa(s)
    s = "".join([c for c in s if c in VALID_IPA_CHARS])
    s = _SPACE_RE.sub(" ", s).strip()
    return s
