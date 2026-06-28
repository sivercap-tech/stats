"""Morphology (§1, §6.2) via pymorphy3.

Two jobs:
  1. At extraction time: parse a matched surface form and report case/number/
     gender (needed so MLM candidates can be inflected to agree) (§2).
  2. At MLM time: inflect a candidate category lemma into the original's
     case/number so the rest of the sentence stays consistent (§6.2).
"""
from __future__ import annotations

import functools

import pymorphy3

# pymorphy grammemes we care about
_CASES = {"nomn", "gent", "datv", "accs", "ablt", "loct",
          "gen2", "acc2", "loc2", "voct"}
_NUMBERS = {"sing", "plur"}
_GENDERS = {"masc", "femn", "neut"}

# map the rarer "second" cases onto their base case for inflection robustness
_CASE_NORM = {"gen2": "gent", "acc2": "accs", "loc2": "loct", "voct": "nomn"}


@functools.lru_cache(maxsize=1)
def analyzer() -> pymorphy3.MorphAnalyzer:
    return pymorphy3.MorphAnalyzer()


def parse_form(surface: str, expected_lemmas: tuple[str, ...] | None = None):
    """Return (lemma, case, number, gender) for ``surface``.

    If ``expected_lemmas`` is given, prefer the parse whose normal form is in
    that set (disambiguates e.g. 'мигрантов' vs spurious parses). Any field that
    pymorphy cannot determine is returned as None.
    """
    m = analyzer()
    parses = m.parse(surface)
    if not parses:
        return (None, None, None, None)
    chosen = None
    if expected_lemmas:
        for p in parses:
            if p.normal_form in expected_lemmas:
                chosen = p
                break
    if chosen is None:
        chosen = parses[0]
    tag = chosen.tag
    case = None
    number = None
    gender = None
    for g in tag.grammemes:
        if g in _CASES:
            case = _CASE_NORM.get(g, g)
        elif g in _NUMBERS:
            number = g
        elif g in _GENDERS:
            gender = g
    return (chosen.normal_form, case, number, gender)


def _grammemes(tag):
    case = number = gender = None
    for g in tag.grammemes:
        if g in _CASES:
            case = _CASE_NORM.get(g, g)
        elif g in _NUMBERS:
            number = g
        elif g in _GENDERS:
            gender = g
    return case, number, gender


def classify_token(token: str, lemma2cat: dict[str, str]):
    """Find the first pymorphy parse whose normal form is a known category lemma.

    Returns (category, lemma, case, number, gender) or None. Used at extraction
    time so homonyms (e.g. 'Казахстан' vs 'казах') are rejected by lemma (§2).
    """
    m = analyzer()
    for p in m.parse(token):
        if p.normal_form in lemma2cat:
            case, number, gender = _grammemes(p.tag)
            return (lemma2cat[p.normal_form], p.normal_form, case, number, gender)
    return None


def inflect_form(lemma: str, case: str | None, number: str | None) -> str | None:
    """Inflect ``lemma`` (a category noun) into the given case/number.

    Returns the inflected surface form, or None if pymorphy cannot inflect.
    Gender is intrinsic to the noun, so we only force case + number (§6.2).
    """
    m = analyzer()
    parses = m.parse(lemma)
    if not parses:
        return None
    # pick a nominative-singular noun parse as the lexeme anchor when possible
    base = None
    for p in parses:
        if p.normal_form == lemma and "NOUN" in p.tag:
            base = p
            break
    if base is None:
        base = parses[0]

    grammemes = set()
    if case:
        grammemes.add(_CASE_NORM.get(case, case))
    if number:
        grammemes.add(number)
    if not grammemes:
        return base.word
    inflected = base.inflect(grammemes)
    if inflected is None:
        # retry with case only (number may be defective for some lexemes)
        if case:
            inflected = base.inflect({_CASE_NORM.get(case, case)})
    return inflected.word if inflected is not None else None
