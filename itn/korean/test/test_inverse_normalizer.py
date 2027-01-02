# Copyright (c) 2026 Zhendong Peng (pzd17@tsinghua.org.cn)
# Licensed under the Apache License, Version 2.0 (the "License");
# http://www.apache.org/licenses/LICENSE-2.0

from pathlib import Path

import pytest

from itn.korean.inverse_normalizer import InverseNormalizer
from itn.korean.rules.cardinal import Cardinal
from itn.korean.rules.decimal import Decimal
from itn.korean.rules.fraction import Fraction
from itn.korean.rules.measure import Measure


DATA = Path(__file__).parent / "data"
CASES = [
    (path.stem, source, expected)
    for path in sorted(DATA.glob("test_cases_*.txt"))
    for line in path.open(encoding="utf-8")
    for source, expected in [line.rstrip("\n").split("~")]
]


@pytest.fixture(scope="module")
def normalizer(shared_pipeline):
    return shared_pipeline(InverseNormalizer)


@pytest.mark.parametrize("category,source,expected", CASES)
def test_source_cases(normalizer, category, source, expected):
    assert normalizer.normalize(source) == expected


def test_source_case_count():
    assert len(CASES) == 209


@pytest.mark.parametrize("category,source,expected", CASES)
def test_source_mapping(normalizer, category, source, expected):
    result = normalizer.normalize_with_mapping(source, include_identity=True)
    assert result.output_text == expected
    for mapping in result.mappings:
        assert source[mapping.input_start:mapping.input_end] == mapping.input_text
        assert expected[mapping.output_start:mapping.output_end] == mapping.output_text


@pytest.mark.parametrize("source,expected", [
    ("네개를", "4개를"),
    ("여섯명만", "6명만"),
    ("열두개", "12개"),
    ("두명부터", "2명부터"),
    ("이분의일 만", "1/2 만"),
    ("이분의일만", "10000/2"),
    ("마이너스이와십분의일만", "-2 10000/10"),
    ("루트구분의이부터", "2/√9 부터"),
    ("마이너스십 킬로그램", "-10 kg"),
    ("마이너스 십점오 도", "-10.5 °"),
    ("일점공오 미터", "1.05 m"),
    ("루트구분의이 미터", "2/√9 m"),
    ("십 미터당초", "10 m/s"),
    ("일점오 달러", "$1.5"),
    ("마이너스일점오", "-1.5"),
    ("삼분", "03"),
    ("오초", "05"),
    ("삼분 오초", "03:05"),
    ("스물세시", "23:00"),
    ("더하기", "+"),
    ("왼쪽 괄호", "("),
    ("영영", "0 0"),
])
def test_additional_semantics(normalizer, source, expected):
    assert normalizer.normalize(source) == expected


@pytest.mark.parametrize("source,expected", [
    ("4만 명이", "4만명이"),
    ("12만명", "12만명"),
    ("12억 명", "12억명"),
    ("만 명이", "10000명이"),
    ("사만 명이", "40000명이"),
])
def test_counted_magnitude(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    result = normalizer.normalize_with_mapping(source, include_identity=True)
    assert result.output_text == expected
    assert [m.input_text for m in result.mappings] == [source]


@pytest.mark.parametrize("source,expected", [
    ("두 개의 항구", "2개의 항구"),
    ("열여덟 개의 메달", "18개의 메달"),
    ("한 명의 의사", "1명의 의사"),
    ("두 개 의자", "2개 의자"),
    ("두 개의자", "2개 의자"),
    ("세대의 차이", "세대의 차이"),
    ("조명의 색", "조명의 색"),
])
def test_counter_genitive(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    assert normalizer.normalize_with_mapping(source).output_text == expected


@pytest.mark.parametrize("source,expected", [
    ("루이 16세 마리 앙투아네트", "루이 16세 마리 앙투아네트"),
    ("루이 16세, 마리 앙투아네트", "루이 16세, 마리 앙투아네트"),
    ("고양이 세 마리", "고양이 3마리"),
    ("열세 마리", "13마리"),
])
def test_written_se_and_animal_counts(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    assert normalizer.normalize_with_mapping(source).output_text == expected


@pytest.mark.parametrize("source,expected", [
    ("무대 조명을 켰다", "무대 조명을 켰다"),
    ("조명", "조명"),
    ("조명이 밝다", "조명이 밝다"),
    ("조명만이", "조명만이"),
    ("조 명을", "1000000000000명을"),
    ("일조명을", "1000000000000명을"),
    ("1조명을", "1조명을"),
])
def test_lighting_and_people_counts(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    assert normalizer.normalize_with_mapping(source).output_text == expected


@pytest.mark.parametrize("source,expected", [
    ("한 시간이", "1시간이"),
    ("두시간", "2시간"),
    ("백 시간", "100 h"),
    ("중요한 시간", "중요한 시간"),
    ("한 시", "1:00"),
    ("이 분야", "이 분야"),
    ("이 분야의 애플리케이션", "이 분야의 애플리케이션"),
    ("이 분", "02"),
    ("이 분 전", "02 전"),
    ("아침 열시반쯤에", "아침 10:30 쯤에"),
    ("세시 반쯤", "3:30 쯤"),
    ("열시 반대편", "10:00 반대편"),
    ("삼십분쯤", "삼십분쯤"),
    ("삼십분쯤에", "삼십분쯤에"),
    ("십초쯤", "십초쯤"),
    ("이분쯤", "이분쯤"),
    ("삼분전", "03 전"),
    ("십초후", "10 후"),
])
def test_duration_and_clock_hours(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    assert normalizer.normalize_with_mapping(source).output_text == expected


@pytest.mark.parametrize("source,kind,members", [
    ("마이너스십칠", "cardinal", {"negative": "마이너스", "integer": "십칠"}),
    ("이천년유월십일", "date", {"year": "이천", "month": "유", "day": "십"}),
    ("일점오만", "decimal", {"integer_part": "일", "fractional_part": "오", "quantity": "만"}),
    ("마이너스이와십분의일", "fraction", {
        "negative": "마이너스", "integer_part": "이와", "denominator": "십", "numerator": "일",
    }),
    ("마이너스십 킬로그램", "measure", {"negative": "마이너스", "value": "십", "units": "킬로그램"}),
    ("일점오 달러", "money", {"value": "일점오", "currency": "달러"}),
    ("두개를", "ordinal", {"integer": "두", "counter": "개", "suffix": "를"}),
    ("공이에삼사오에육칠팔구", "telephone", {"number_part": "공이에삼사오에육칠팔구"}),
    ("오후 두시 반", "time", {"prefix": "오후", "hours": "두", "minutes": "반"}),
    ("더하기", "whitelist", {"value": "더하기"}),
    ("한국어", "word", {"value": "한국어"}),
])
def test_raw_fields(normalizer, source, kind, members):
    tagged = normalizer.tag(source)
    parser = normalizer.token_parser()
    parser.parse(tagged)
    assert len(parser.tokens) == 1
    assert parser.tokens[0].name == kind
    assert parser.tokens[0].members == members
    assert normalizer.verbalize(tagged) == normalizer.normalize(source)


@pytest.mark.parametrize("size", [1, 32, 257])
def test_unbounded_fraction_swap(normalizer, size):
    denominator = "영점" + "일이삼" * size
    numerator = "이점" + "오육칠" * (size + 1)
    source = "마이너스" + denominator + "분의" + numerator
    expected = "-2." + "567" * (size + 1) + "/0." + "123" * size
    result = normalizer.normalize_with_mapping(source)
    assert result.output_text == expected
    assert len(result.mappings) == 1
    assert result.mappings[0].input_text == source
    assert result.mappings[0].token_type == "fraction"


@pytest.mark.parametrize("source", ["영영영", "박사", "이분의일", "일점오 달러", "한글\\경로\"{x}"])
def test_nbest_mapping_synchronization(normalizer, source):
    outputs = normalizer.normalize(source, nbest=3)
    mapped = normalizer.normalize_with_mapping(source, nbest=3, include_identity=True)
    assert [result.output_text for result in mapped] == outputs
    assert len(outputs) == len(set(outputs))
    assert outputs[0] == normalizer.normalize(source)
    for result in mapped:
        for mapping in result.mappings:
            assert source[mapping.input_start:mapping.input_end] == mapping.input_text
            assert result.output_text[mapping.output_start:mapping.output_end] == mapping.output_text


def test_escaping_and_multibyte_offsets(normalizer):
    source = '한글\\경로"{x} 오천원'
    result = normalizer.normalize_with_mapping(source, include_identity=True)
    assert result.output_text == '한글\\경로"{x} ₩5000'
    assert [(m.input_text, m.output_text, m.token_type) for m in result.mappings] == [
        ('한글\\경로"{x}', '한글\\경로"{x}', "word"),
        ("오천원", "₩5000", "money"),
    ]
    assert result.mappings[1].input_start == source.index("오천원")
    parser = normalizer.token_parser()
    parser.parse(normalizer.tag(source))
    assert parser.tokens[0].members["value"] == '한글\\경로"{x}'


@pytest.mark.parametrize("source", [
    "원하는 대로",
    "말한 대로",
    "약속한 대로",
    "말한 대로부터",
])
def test_preserve_daero(normalizer, source):
    assert normalizer.normalize(source) == source
    assert normalizer.normalize_with_mapping(source).output_text == source


@pytest.mark.parametrize("source, expected", [
    ("차 한 대가 있다", "차 1대가 있다"),
    ("한 대", "1대"),
])
def test_dae_counter_kept(normalizer, source, expected):
    assert normalizer.normalize(source) == expected


@pytest.mark.parametrize("source,expected", [
    ("양 팀은", "양 팀은"),
    ("양 팀", "양 팀"),
    ("고양 팀은", "고양 팀은"),
    ("김 양", "김 ms."),
])
def test_both_teams_and_honorific(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    assert normalizer.normalize_with_mapping(source).output_text == expected


@pytest.mark.parametrize("source,expected", [
    ("산 채로", "산 채로"),
    ("산 채로 넘기는 것이다.", "산 채로 넘기는 것이다."),
    ("산", "mt."),
])
def test_alive_and_mountain_abbreviation(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    assert normalizer.normalize_with_mapping(source).output_text == expected


@pytest.mark.parametrize("source,expected", [
    ("드문 일이 아니라는", "드문 일이 아니라는"),
    ("일이", "1 2"),
    ("드문 일 이", "드문 1 2"),
])
def test_rare_event_and_separate_digits(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    assert normalizer.normalize_with_mapping(source).output_text == expected


@pytest.mark.parametrize("source,expected", [
    ("열대 우림을 따라", "열대 우림을 따라"),
    ("열대 저기압", "열대 저기압"),
    ("열대 폭풍인", "열대 폭풍인"),
    ("열대 가든 시티로", "열대 가든 시티로"),
    ("아열대 우림", "아열대 우림"),
    ("차 열대", "차 10대"),
    ("차 열 대가 있다", "차 10대가 있다"),
])
def test_tropical_and_dae_counter(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    assert normalizer.normalize_with_mapping(source).output_text == expected


@pytest.mark.parametrize("source,expected", [
    ("10억 달러", "$1000000000"),
    ("1억 370만 달러", "$103700000"),
    ("1억 2,000만 원", "₩120000000"),
    ("1조 2,000억 원", "₩1200000000000"),
    ("4,200만 유로", "€42000000"),
    ("3조원", "₩3000000000000"),
    ("2경 엔", "¥20000000000000000"),
    ("0만 원", "₩0"),
    ("십억 달러", "$1000000000"),
])
def test_money_with_written_magnitude(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    result = normalizer.normalize_with_mapping(source)
    assert result.output_text == expected
    assert [(m.token_type, m.input_text) for m in result.mappings] == [("money", source)]


@pytest.mark.parametrize("source", [
    "100만 원주민이 살고 있다",
    "10만 불법 체류자",
    "10만 엔지니어",
    "1억 원만한 관계",
    "10만 원로 회원이 참석했다",
    "1만 원가 항목을 검토했다",
    "1만 불가 판정",
    "1만 원가,",
    "1만 불가!",
])
def test_written_magnitude_before_non_currency_word(normalizer, source):
    assert normalizer.normalize(source) == source
    result = normalizer.normalize_with_mapping(source)
    assert result.output_text == source
    assert all(m.token_type != "money" for m in result.mappings)


@pytest.mark.parametrize("amount,ending,expected", [
    ("10만 달러", "를", "$100000 를"),
    ("10만 달러", "로", "$100000 로"),
    ("10만 원", "이", "₩100000 이"),
    ("10만 불", "이", "$100000 이"),
    ("10만 달러", "가", "$100000 가"),
    ("10만 불", "로부터", "$100000 로부터"),
    ("10만 엔", "으로!", "¥100000 으로!"),
    ("10만 위안", "으로부터", "¥100000 으로부터"),
    ("10만 원", "으로", "₩100000 으로"),
    ("1억 원", "만", "₩100000000 만"),
    ("1억 원", "만이", "₩100000000 만이"),
    ("10억 달러", ",", "$1000000000 ,"),
    ("10만 달러", "를!", "$100000 를!"),
])
def test_written_money_ending(normalizer, amount, ending, expected):
    source = amount + ending
    assert normalizer.normalize(source) == expected
    result = normalizer.normalize_with_mapping(source)
    assert result.output_text == expected
    assert [m.input_text for m in result.mappings if m.token_type == "money"] == [amount]


@pytest.mark.parametrize("separator,second", [
    ("/", "십만 원"),
    ("/", "10만 원"),
    (",", "십만 원"),
    (",", "10만 원"),
    ("만/", "십만 원"),
    ("만/", "10만 원"),
    (".", "십만 원"),
])
@pytest.mark.parametrize("space", ["", " "])
def test_money_after_written_amount(normalizer, separator, space, second):
    source = f"1억 원{separator}{space}{second}"
    expected = f"₩100000000 {separator} ₩100000"
    assert normalizer.normalize(source) == expected
    result = normalizer.normalize_with_mapping(source)
    assert result.output_text == expected
    assert [(m.input_text, m.output_text) for m in result.mappings if m.token_type == "money"] == [
        ("1억 원", "₩100000000"),
        (second, "₩100000"),
    ]


@pytest.mark.parametrize("space", ["", " "])
def test_decimal_after_written_money(normalizer, space):
    source = f"1억 원/{space}.5억달러"
    expected = "₩100000000 / .5억달러"
    assert normalizer.normalize(source) == expected
    result = normalizer.normalize_with_mapping(source)
    assert result.output_text == expected
    assert [m.input_text for m in result.mappings if m.token_type == "money"] == ["1억 원"]


def test_money_with_written_magnitude_boundary(normalizer):
    assert normalizer.normalize("1.5억달러") == "1.5억달러"
    assert normalizer.normalize_with_mapping("1.5억달러").output_text == "1.5억달러"
    result = normalizer.normalize_with_mapping("1.5억 달러")
    assert "5억 달러" not in [m.input_text for m in result.mappings]


@pytest.mark.parametrize("source, expected", [
    ("학대 등의 이유로", "학대 등의 이유로"),
    ("이 유로", "€2"),
    ("십이유로", "€12"),
])
def test_reason_and_euro_amounts(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    assert normalizer.normalize_with_mapping(source).output_text == expected


@pytest.mark.parametrize("source,expected", [
    ("경기가 끝난 후", "경기가 끝난 후"),
    ("경 기가", "10000000000000000 GB"),
    ("십육기가", "16 GB"),
    ("경기가바이트", "10000000000000000 GB"),
])
def test_match_and_gigabytes(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    assert normalizer.normalize_with_mapping(source).output_text == expected


@pytest.mark.parametrize("source, expected", [
    ("소방 구조 대원들이", "소방 구조 대원들이"),
    ("구조 대원", "구조 대원"),
    ("인명구조 대원", "인명구조 대원"),
    ("긴급구조 대원", "긴급구조 대원"),
    ("119구조 대원", "119구조 대원"),
    ("구조", "9000000000000"),
    ("구조 원", "₩9000000000000"),
])
def test_rescue_workers_and_trillions(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    assert normalizer.normalize_with_mapping(source).output_text == expected


@pytest.mark.parametrize("source,expected", [
    ("경영 개선이 이루어졌다.", "경영 개선이 이루어졌다."),
    ("경 영", "10000000000000000 0"),
])
def test_management_and_separate_numbers(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    assert normalizer.normalize_with_mapping(source).output_text == expected


@pytest.mark.parametrize("source,expected", [
    ("만일 확인되면", "만일 확인되면"),
    ("만일 내일 비가 온다면", "만일 내일 비가 온다면"),
    ("만일 오 분 후에 오면", "만일 05 후에 오면"),
    ("만일", "10001"),
    ("만일 이상", "10001 이상"),
    ("만일 원 이상이면", "₩10001 이상이면"),
    ("만일 명이 모이면", "10001명이 모이면"),
])
def test_conditional_manil_and_cardinal(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    assert normalizer.normalize_with_mapping(source).output_text == expected


@pytest.mark.parametrize("source,expected", [
    ("만 오백", "10500"),
    ("이백오십만 삼천", "2503000"),
    ("삼억 이천만 오백", "320000500"),
    ("마이너스 이만 삼천", "-23000"),
    ("만 이천 원", "₩12000"),
    ("이억 오천만 원", "₩250000000"),
    ("십이만 삼천 킬로미터", "123000 km"),
    ("만 십팔 세", "10000 18 세"),
    ("십만 이상", "100000 이상"),
])
def test_space_after_magnitude_unit(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    assert normalizer.normalize_with_mapping(source).output_text == expected


@pytest.mark.parametrize("source,expected", [
    ("오 분만 기다려 주세요", "05 만 기다려 주세요"),
    ("오 분만이 남았다", "05 만이 남았다"),
    ("만 원만 빌려줘", "₩10000 만 빌려줘"),
    ("백 미터만", "100 m 만"),
    ("삼십 퍼센트만", "30 % 만"),
    ("이천이십육년만", "2026년 만"),
    ("세 번째만", "3번째 만"),
    ("오만 원", "₩50000"),
    ("이십오만 명", "250000명"),
    ("삼천만", "30000000"),
    ("만 이천 원만", "₩12000 만"),
    ("이만 삼만", "20000 30000"),
    ("십만 이십만", "100000 200000"),
    ("이만 삼만 원", "20000 ₩30000"),
])
def test_particle_man_after_a_number(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    assert normalizer.normalize_with_mapping(source).output_text == expected


def test_zero_is_three_tokens(normalizer):
    parser = normalizer.token_parser()
    parser.parse(normalizer.tag("영영영"))
    assert [token.members for token in parser.tokens] == [{"integer": "영"}] * 3
    assert normalizer.normalize("영영영") == "0 0 0"


@pytest.mark.parametrize("source,expected", [
    ("삼 분의 일을", "1/3 을"),
    ("삼 분의일을", "1/3 을"),
    ("삼분의 일", "1/3"),
    ("삼 분", "03"),
    ("삼 분의 일을 조종했다고", "1/3 을 조종했다고"),
    ("십 분의 이야기", "10 의 이야기"),
    ("이 분의 이름", "02 의 이름"),
    ("오 분의 영상", "05 의 영상"),
    ("삼 분의 일정", "03 의 일정"),
])
def test_fraction_spacing(normalizer, source, expected):
    assert normalizer.normalize(source) == expected
    assert normalizer.normalize_with_mapping(source).output_text == expected


def test_mixed_fraction_has_only_regular_spaces(normalizer):
    result = normalizer.normalize("마이너스이와십분의일 만")
    assert result == "-2 1/10 만"
    assert "\u00a0" not in result


def test_empty_input(normalizer):
    assert normalizer.normalize("") == ""
    assert normalizer.normalize("") == normalizer.normalize_with_mapping("").output_text
    assert normalizer.normalize("", nbest=3) == [""]


@pytest.mark.parametrize("source", [" ", "\t", "\n", " \t\n "])
def test_whitespace_only_input(normalizer, source):
    tagged = normalizer.tag(source)
    parser = normalizer.token_parser()
    parser.parse(tagged)
    assert len(parser.tokens) == 1
    assert parser.tokens[0].name == "word"
    assert parser.tokens[0].members == {"value": source}
    assert normalizer.verbalize(tagged) == ""
    assert normalizer.normalize(source) == ""
    assert normalizer.normalize(source, nbest=3) == [""]
    mapped = normalizer.normalize_with_mapping(source, nbest=3, include_identity=True)
    assert [result.output_text for result in mapped] == [""]
    assert all(mapping.output_text == "" for mapping in mapped[0].mappings)


@pytest.mark.parametrize("kind,source,expected", [
    ("fraction", "마이너스이와십분의일", "-2 1/10"),
    ("measure", "마이너스십 킬로그램", "-10 kg"),
])
def test_standalone_reordered_rule(kind, source, expected):
    cardinal = Cardinal()
    rule = Fraction(cardinal, Decimal(cardinal)) if kind == "fraction" else Measure(cardinal)
    assert rule.normalize(source) == expected
    assert rule.normalize_with_mapping(source).output_text == expected
