"""Morphology: candidate inflection must agree with the original case/number,
and homonyms must be rejected by lemma (the Казахстан≠казах guard)."""
from utils import morph


def test_inflect_plural_genitive():
    assert morph.inflect_form("мигрант", "gent", "plur") == "мигрантов"
    assert morph.inflect_form("таджик", "gent", "plur") == "таджиков"


def test_inflect_nominative_singular_is_lemma():
    assert morph.inflect_form("узбек", "nomn", "sing") == "узбек"


def test_classify_token_rejects_homonym():
    lemma2cat = {"казах": "казах"}
    # 'Казахстан' must NOT be classified as казах
    assert morph.classify_token("Казахстане", lemma2cat) is None
    # but a real казах form must be
    res = morph.classify_token("казахов", lemma2cat)
    assert res is not None and res[0] == "казах"


def test_parse_form_reports_case_number():
    lemma, case, number, gender = morph.parse_form("мигрантов", ("мигрант",))
    assert lemma == "мигрант"
    assert number == "plur"
    assert case == "gent"
