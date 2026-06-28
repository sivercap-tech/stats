"""enum_detector is pure-lexical; pin its behaviour so the enumeration-leakage
guard cannot silently regress."""
from utils.enum_detector import audit_enum_context, matched_ethnonym_terms


def _row(text):
    return {"local_context_raw": text, "left_context": "", "right_context": ""}


def test_coordinated_ethnonyms_flagged():
    a = audit_enum_context(_row("понаехали узбеки и таджики опять"))
    assert a.enum_like is True
    assert a.enum_ethnonym_count >= 2
    assert "coordinated_ethnonyms" in a.enum_reason or "comma_list" in a.enum_reason


def test_sequence_without_conjunction_flagged():
    a = audit_enum_context(_row("узбеки таджики киргизы везде"))
    assert a.enum_like is True
    assert "ethnonym_sequence" in a.enum_reason


def test_single_ethnonym_not_enum():
    a = audit_enum_context(_row("этот таджик работает хорошо"))
    assert a.enum_like is False
    assert a.enum_ethnonym_count == 1


def test_out_of_category_ethnonyms_detected():
    # киргиз/кавказ are outside the 12-category set but the detector must see them
    terms = matched_ethnonym_terms("киргизы и кавказцы")
    assert "кыргыз" in terms
    assert "кавказ" in terms
