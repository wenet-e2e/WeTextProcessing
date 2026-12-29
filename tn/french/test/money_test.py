import pytest

from tn.french.normalizer import Normalizer


@pytest.fixture(scope="module")
def normalizer(shared_pipeline):
    return shared_pipeline(Normalizer)


@pytest.mark.parametrize("written, spoken", [
    ("3,50 €", "trois euros cinquante"),
    ("3,5 €", "trois euros cinquante"),
    ("3,05 €", "trois euros cinq"),
    ("3,00 €", "trois euros"),
    ("1 €", "un euro"),
    ("0 €", "zéro euro"),
    ("1 000 €", "mille euros"),
    ("100,50€", "cent euros cinquante"),
    ("12 € 50", "douze euros cinquante"),
    ("12€50", "douze euros cinquante"),
    ("12 € 05", "douze euros cinq"),
    ("12 €50", "douze euros cinquante"),
    ("12 € 00", "douze euros"),
    ("3,1001 €", "trois virgule un zéro zéro un euros"),
    ("1,234 £", "une virgule deux cent trente-quatre livre"),
    ("€20", "vingt euros"),
    ("0,50 €", "cinquante centimes"),
    ("0,01 €", "un centime"),
    ("-5 €", "moins cinq euros"),
    ("1,234 €", "un virgule deux cent trente-quatre euro"),
    ("2,20 $", "deux dollars vingt"),
    ("21 £", "vingt et une livres"),
    ("0,02 £", "deux pence"),
    ("20 CHF", "vingt francs suisses"),
    ("0,5 ¥", "zéro virgule cinq yen"),
    ("1 000 000 €", "un million d'euros"),
    ("2 millions $", "deux millions de dollars"),
    ("2,5 milliards €", "deux virgule cinq milliards d'euros"),
    ("il coûte 25 €.", "il coûte vingt-cinq euros."),
])
def test_money(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    result = normalizer.normalize_with_mapping(written, include_identity=True)
    assert result.output_text == spoken
    for mapping in result.mappings:
        assert written[mapping.input_start:mapping.input_end] == mapping.input_text
        assert spoken[mapping.output_start:mapping.output_end] == mapping.output_text


def test_money_keeps_raw_fields(normalizer):
    assert normalizer.tag("3,50 €").strip() == 'money { integer_part: "3" fractional_part: "50" currency: "€" }'
