from __future__ import annotations

import re
import unicodedata


SUBSCRIPT_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_BIG_GAP_PATTERNS = (
    re.compile(r"\.3(?:\s+\.3)+\.{3}(?:\s+\.{3})+"),
    re.compile(r"\.{3}(?:\s+\.{3})+"),
    re.compile(r"\.\.\.\.\.\."),
    re.compile(r"……"),
    re.compile(r"…"),
    re.compile(r"\.\.\."),
)


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(SUBSCRIPT_DIGITS)


def normalize_gap_markers(text: str) -> str:
    value = normalize_unicode(str(text))
    for pattern in _BIG_GAP_PATTERNS:
        value = pattern.sub(" <big_gap> ", value)
    value = re.sub(r"\bxx\b", " <gap> ", value)
    value = re.sub(r"(?<!\w)x(?!\w)", " <gap> ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def normalize_training_text(text: str) -> str:
    value = normalize_gap_markers(text)
    value = value.replace("ḫ", "h").replace("Ḫ", "H")
    value = re.sub(r"\s+([,.;:!?])", r"\1", value)
    return value.strip()
