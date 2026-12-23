import pytest

from tn.french.normalizer import Normalizer
from tn.french.rules.cardinal import Cardinal
from tn.french.rules.decimal import Decimal
from tn.french.rules.electronic import Electronic
from tn.french.rules.measure import Measure


@pytest.fixture(scope="module")
def rules():
    cardinal = Cardinal()
    return {"measure": Measure(cardinal, Decimal(cardinal)), "electronic": Electronic(cardinal)}


@pytest.fixture(scope="module")
def normalizer(shared_pipeline):
    return shared_pipeline(Normalizer)


CASES = [
    ("measure", "1 kg", "un kilogramme", {"integer": "1", "units": "kg"}),
    ("measure", "2 kg", "deux kilogrammes", {"integer": "2", "units": "kg"}),
    ("measure", "0 km", "zéro kilomètre", {"integer": "0", "units": "km"}),
    ("measure", "1,5 km", "un virgule cinq kilomètre",
     {"integer_part": "1", "fractional_part": "5", "units": "km"}),
    ("measure", "-2,5 km", "moins deux virgule cinq kilomètres",
     {"negative": "-", "integer_part": "2", "fractional_part": "5", "units": "km"}),
    ("measure", "5 km/s", "cinq kilomètres par seconde", {"integer": "5", "units": "km/s"}),
    ("measure", "2 m²", "deux mètres carrés", {"integer": "2", "units": "m²"}),
    ("measure", "2 m3", "deux mètres cubes", {"integer": "2", "units": "m3"}),
    ("measure", "2 °F", "deux degrés fahrenheit", {"integer": "2", "units": "°F"}),
    ("measure", "2 ko", "deux kilooctets", {"integer": "2", "units": "ko"}),
    ("measure", "2 kb", "deux kilobits", {"integer": "2", "units": "kb"}),
    ("measure", "80 s", "quatre-vingts secondes", {"integer": "80", "units": "s"}),
    ("measure", "1 h", "une heure", {"integer": "1", "units": "h"}),
    ("measure", "21 min", "vingt et une minutes", {"integer": "21", "units": "min"}),
    ("measure", "81 kcal", "quatre-vingt-une kilocalories", {"integer": "81", "units": "kcal"}),
    ("measure", "1 km/h", "un kilomètre par heure", {"integer": "1", "units": "km/h"}),
    ("measure", "18%", "dix-huit pour cent", {"integer": "18", "units": "%"}),
    ("electronic", "a0@gmail.com", "a zéro arobase gmail point com",
     {"username": "a0", "domain": "gmail.com"}),
    ("electronic", "@jensen", "arobase j e n s e n", {"username": "jensen"}),
    ("electronic", "https://google.fr", "h t t p s deux-points slash slash g o o g l e point FR",
     {"protocol": "https://", "domain": "google.fr"}),
    ("electronic", "gmail.com.", "gmail point com.", {"domain": "gmail.com."}),
]


@pytest.mark.parametrize("kind,written,spoken,fields", CASES)
def test_new_rules_and_raw_fields(rules, kind, written, spoken, fields):
    rule = rules[kind]
    tagged = rule.tag(written)
    parser = rule.token_parser()
    parser.parse(tagged)
    assert len(parser.tokens) == 1
    assert parser.tokens[0].members == fields
    assert rule.verbalize(tagged) == spoken
    assert rule.normalize(written) == spoken


@pytest.mark.parametrize("kind,written,spoken,fields", CASES)
def test_pipeline_and_mapping(normalizer, kind, written, spoken, fields):
    assert normalizer.normalize(written) == spoken
    result = normalizer.normalize_with_mapping(written, include_identity=True)
    assert result.output_text == spoken
    assert len(result.mappings) == 1
    assert result.mappings[0].token_type == kind
    for mapping in result.mappings:
        assert written[mapping.input_start:mapping.input_end] == mapping.input_text
        assert spoken[mapping.output_start:mapping.output_end] == mapping.output_text


@pytest.mark.parametrize("written,spoken", [
    ("les 80s", "les eighties"),
    ("18,5%", "dix-huit virgule cinq pour cent"),
    ("M. Dupont", "monsieur Dupont"),
    ("Mme Dupont", "madame Dupont"),
])
def test_existing_rules_and_whitelist(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
