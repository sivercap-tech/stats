"""Enumeration-like context detector for convergence robustness checks.

The detector is intentionally lexical and transparent. It is meant to flag
contexts where an ethnonym may be part of a list/regional frame rather than a
role substitution frame.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class EnumAudit:
    enum_like: bool
    enum_ethnonym_count: int
    enum_matched_terms: str
    enum_reason: str


ETHNONYM_PATTERNS: dict[str, re.Pattern[str]] = {
    "таджик": re.compile(r"\bтаджик\w*\b", re.IGNORECASE),
    "узбек": re.compile(r"\bузбек\w*|\bузбеч\w*", re.IGNORECASE),
    "казах": re.compile(r"\bказах\w*|\bказаш\w*", re.IGNORECASE),
    "кыргыз": re.compile(r"\bкыргыз\w*|\bкиргиз\w*", re.IGNORECASE),
    "азербайджанец": re.compile(r"\bазербайджан\w*", re.IGNORECASE),
    "армянин": re.compile(r"\bармян\w*", re.IGNORECASE),
    "американец": re.compile(r"\bамерикан\w*", re.IGNORECASE),
    "немец": re.compile(r"\bнемец\w*|\bнемц\w*|\bнемк\w*", re.IGNORECASE),
    "кавказ": re.compile(r"\bкавказ\w*", re.IGNORECASE),
    "среднеазиат": re.compile(r"\bсреднеазиат\w*", re.IGNORECASE),
    "центральноазиат": re.compile(r"\bцентральноазиат\w*", re.IGNORECASE),
}

LIST_MARKER_RE = re.compile(
    r"[,;/]|(?:\bи\b)|(?:\bили\b)|(?:\bда\b)|(?:\bтоже\b)|"
    r"(?:\bвсе\s+эти\b)|(?:\bвсякие\b)|(?:\bнапример\b)|(?:\bтипа\b)",
    re.IGNORECASE,
)

COORDINATED_ETHNONYMS_RE = re.compile(
    r"(таджик\w*|узбек\w*|узбеч\w*|казах\w*|казаш\w*|кыргыз\w*|киргиз\w*|"
    r"азербайджан\w*|армян\w*|американ\w*|немец\w*|немц\w*|немк\w*|"
    r"кавказ\w*|среднеазиат\w*|центральноазиат\w*)"
    r"(?:\s*(?:,|/|;|\bи\b|\bили\b|\bда\b|\bтоже\b)\s+)"
    r"(таджик\w*|узбек\w*|узбеч\w*|казах\w*|казаш\w*|кыргыз\w*|киргиз\w*|"
    r"азербайджан\w*|армян\w*|американ\w*|немец\w*|немц\w*|немк\w*|"
    r"кавказ\w*|среднеазиат\w*|центральноазиат\w*)",
    re.IGNORECASE,
)

SEQUENCE_ETHNONYMS_RE = re.compile(
    r"(таджик\w*|узбек\w*|узбеч\w*|казах\w*|казаш\w*|кыргыз\w*|киргиз\w*)"
    r"\s+"
    r"(таджик\w*|узбек\w*|узбеч\w*|казах\w*|казаш\w*|кыргыз\w*|киргиз\w*)"
    r"(?:\s+(таджик\w*|узбек\w*|узбеч\w*|казах\w*|казаш\w*|кыргыз\w*|киргиз\w*))?",
    re.IGNORECASE,
)


def _window_text(row: dict[str, object]) -> str:
    raw = str(row.get("local_context_raw", "") or "")
    left = str(row.get("left_context", "") or "")
    right = str(row.get("right_context", "") or "")
    if raw:
        return raw
    return f"{left[-240:]} [TARGET] {right[:240]}"


def matched_ethnonym_terms(text: str) -> list[str]:
    return [name for name, pattern in ETHNONYM_PATTERNS.items() if pattern.search(text)]


def audit_enum_context(row: dict[str, object]) -> EnumAudit:
    text = _window_text(row)
    terms = matched_ethnonym_terms(text)
    reasons: list[str] = []
    has_list_marker = bool(LIST_MARKER_RE.search(text))
    if len(terms) >= 2:
        reasons.append("multiple_ethnonyms")
    if len(terms) >= 2 and has_list_marker:
        reasons.append("comma_list")
    if COORDINATED_ETHNONYMS_RE.search(text):
        reasons.append("coordinated_ethnonyms")
    if SEQUENCE_ETHNONYMS_RE.search(text):
        reasons.append("ethnonym_sequence")
    if len(terms) >= 1 and re.search(r"\b(?:все\s+эти|всякие|например|типа)\b", text, re.IGNORECASE):
        reasons.append("explicit_list_marker")
    return EnumAudit(
        enum_like=bool(reasons),
        enum_ethnonym_count=len(terms),
        enum_matched_terms=";".join(terms),
        enum_reason=";".join(dict.fromkeys(reasons)),
    )
