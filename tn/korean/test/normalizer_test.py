# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
# Copyright (c) 2026 Zhendong Peng (pzd17@tsinghua.org.cn)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path

import pytest

from tn.korean.normalizer import Normalizer


def original_cases():
    cases = []
    for path in sorted((Path(__file__).parent / "data").glob("test_cases_*.txt")):
        with path.open(encoding="utf-8", newline="") as stream:
            for index, line in enumerate(stream, 1):
                if line.endswith("\n"):
                    line = line[:-1]
                written, spoken = line.split("~")
                cases.append(pytest.param(written, spoken, id="{}-{}".format(path.stem, index)))
    return cases


CASES = original_cases()


@pytest.fixture(scope="module")
def normalizer(shared_pipeline):
    return shared_pipeline(Normalizer)


@pytest.mark.parametrize("written, spoken", [
    ("대리운반 - 특히", "대리운반 - 특히"),
    ("크기는 - 엄청난 수량으로 인해 - 가려진다!", "크기는 - 엄청난 수량으로 인해 - 가려진다!"),
    ("10 - 3", "십 마이너스 삼"),
])
def test_spaced_hyphen(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("041(334)7112", "영사일 삼삼사 칠일일이"),
    ("02(1234)5678", "영이 일이삼사 오육칠팔"),
])
def test_parenthesized_exchange(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    result = normalizer.normalize_with_mapping(written)
    assert result.output_text == spoken
    mapping, = result.mappings
    assert mapping.token_type == "telephone"
    assert mapping.input_text == written


@pytest.mark.parametrize("written, spoken", [
    ("2024(123)2025", "이천이십사 마이너스 백이십삼 이천이십오"),
    ("041(334)71123", "영 사십일 마이너스 삼백삼십사 칠만천백이십삼"),
])
def test_parenthesized_exchange_boundaries(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    result = normalizer.normalize_with_mapping(written)
    assert result.output_text == spoken
    assert all(mapping.token_type != "telephone" for mapping in result.mappings)


def test_original_fixture_count_and_trailing_spaces():
    assert len(CASES) == 395
    assert CASES[68].values == ("2024년", "이천이십사년 ")


@pytest.mark.parametrize("written, spoken", CASES)
def test_original(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken


@pytest.mark.parametrize("written, spoken", CASES)
def test_original_mapping(normalizer, written, spoken):
    result = normalizer.normalize_with_mapping(written, include_identity=True)
    assert result.output_text == spoken
    for mapping in result.mappings:
        assert written[mapping.input_start:mapping.input_end] == mapping.input_text
        assert spoken[mapping.output_start:mapping.output_end] == mapping.output_text


@pytest.mark.parametrize("written", ["2024년", "1/2", "$10", "10:30", "12.5kg", "abc@gmail.com"])
def test_nbest_mapping_synchronization(normalizer, written):
    outputs = normalizer.normalize(written, nbest=3)
    mapped = normalizer.normalize_with_mapping(written, nbest=3, include_identity=True)
    assert [result.output_text for result in mapped] == outputs
    assert len(outputs) == len(set(outputs))
    assert outputs[0] == normalizer.normalize(written)


def test_tag_then_verbalize_matches_normalize(normalizer):
    for param in CASES:
        written, spoken = param.values
        assert normalizer.verbalize(normalizer.tag(written)) == spoken


def test_escaped_word_round_trips(normalizer):
    written = '경로\\a"b'
    parser = normalizer.token_parser()
    parser.parse(normalizer.tag(written))
    assert [token.members for token in parser.tokens] == [{"value": written}]
    assert normalizer.normalize(written) == written


@pytest.mark.parametrize("written, spoken", [
    ("1,000", "천"),
    ("1,000,000", "백만"),
    ("-1,234", "마이너스 천이백삼십사"),
    ("1.000", "일점영영영"),
])
def test_grouped_cardinals_and_decimal_punctuation(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.verbalize(normalizer.tag(written)) == spoken
    assert normalizer.normalize_with_mapping(written, include_identity=True).output_text == spoken


def test_grouped_cardinal_raw_field(normalizer):
    parser = normalizer.token_parser()
    parser.parse(normalizer.tag("1,000,000"))
    assert [(token.name, token.members) for token in parser.tokens] == [
        ("cardinal", {"integer": "1,000,000"})
    ]


@pytest.mark.parametrize("written", ["1,0000", "12,3456", "1,234567"])
def test_grouped_cardinals_do_not_consume_numeric_prefixes(normalizer, written):
    parser = normalizer.token_parser()
    parser.parse(normalizer.tag(written))
    assert all(
        "," not in token.members.get("integer", "")
        for token in parser.tokens if token.name == "cardinal"
    )
    assert "," in normalizer.normalize(written)


@pytest.mark.parametrize("written, spoken", [
    ("20 !", "이십 !"),
    ("20!", "이십!"),
    ("1/2.", "이분의 일."),
    ("3분의1.", "삼분의 일."),
    ("20 , 30", "이십 , 삼십"),
    ("[ 20 ]", "[ 이십 ]"),
])
def test_explicit_punctuation_spacing_is_preserved(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.verbalize(normalizer.tag(written)) == spoken
    assert normalizer.normalize_with_mapping(written, include_identity=True).output_text == spoken


def test_empty_input(normalizer):
    assert normalizer.normalize("") == ""
    assert normalizer.normalize("", nbest=3) == [""]
    assert normalizer.normalize_with_mapping("").output_text == ""


@pytest.mark.parametrize("written", [" ", "\t", "\n", " \t\n ", "\u00a0"])
def test_whitespace_only_input(normalizer, written):
    tagged = normalizer.tag(written)
    parser = normalizer.token_parser()
    parser.parse(tagged)
    assert len(parser.tokens) == 1
    assert parser.tokens[0].name == "word"
    assert parser.tokens[0].members == {"value": written}
    assert normalizer.verbalize(tagged) == ""
    assert normalizer.normalize(written, nbest=3) == [""]
    mapped = normalizer.normalize_with_mapping(written, nbest=3, include_identity=True)
    assert [result.output_text for result in mapped] == [""]
    assert all(mapping.output_text == "" for mapping in mapped[0].mappings)


@pytest.mark.parametrize("written, spoken", [
    ("(50 mi)", "오십"),
    ("(50", "오십"),
    ("(50)", "마이너스 오십"),
    ("( 50 )", "마이너스 오십"),
    ("-50", "마이너스 오십"),
    ("+50", "오십"),
])
def test_cardinal_signs(normalizer, written, spoken):
    output = normalizer.normalize(written)
    assert output == normalizer.normalize_with_mapping(written).output_text
    if written in ("(50 mi)", "(50"):
        assert "마이너스" not in output
        assert spoken in output
    else:
        assert output == spoken


@pytest.mark.parametrize("written, spoken", [
    ("얻을 수 있는", "얻을 수 있는"),
    ("(수)", "수요일"),
    ("28일수", "이십팔일 수요일"),
    ("수요일", "수요일"),
])
def test_weekday_context(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written", ["46㎞", "46km"])
def test_kilometer_spellings(normalizer, written):
    assert normalizer.normalize(written) == "사십육 킬로미터"
    assert normalizer.normalize_with_mapping(written).output_text == "사십육 킬로미터"


@pytest.mark.parametrize("written", ["5.2ℓ", "5.2L", "5.2l"])
def test_liter_spellings(normalizer, written):
    assert normalizer.normalize(written) == "오점이 리터"
    assert normalizer.normalize_with_mapping(written).output_text == "오점이 리터"


@pytest.mark.parametrize("written, spoken", [
    ("H5N1", "H 오 N 일"),
    ("H5N1으로", "H 오 N 일 으로"),
    ("H3N2", "H 삼 N 이"),
    ("H5N10", "H 오 N 십"),
    ("H10N1", "H 십 N 일"),
    ("300N", "삼백 뉴턴"),
])
def test_influenza_subtypes_and_newtons(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("0.25%p", "영점이오 퍼센트포인트"),
    ("0.25%", "영점이오 퍼센트"),
])
def test_percentage_points(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("2-4%의 저금리", "이 퍼센트에서 사 퍼센트의 저금리"),
    ("2-4%", "이 퍼센트에서 사 퍼센트"),
    ("2.5-4.75%", "이점오 퍼센트에서 사점칠오 퍼센트"),
    ("-4%", "마이너스 사 퍼센트"),
])
def test_percentage_range(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("120~160", "백이십 부터 백육십"),
    (" 120~160 ", "백이십 부터 백육십"),
    ("선상에는 120~160 세제곱미터", "선상에는 백이십 부터 백육십 세제곱미터"),
    ("120~160 원", "백이십 부터 백육십 원"),
    ("1~3", "일 부터 삼"),
    ("3~1", "삼 부터 일"),
    ("1,000~2,000", "천 부터 이천"),
    ("1~3 및 4~5", "일 부터 삼 및 사 부터 오"),
    ("120-160", "백이십 마이너스 백육십"),
    ("120 ~ 160", "백이십 ~ 백육십"),
    ("1~2~3", "일 ~ 이 ~ 삼"),
    ("A1~3", "A 일 ~ 삼"),
    ("안녕~", "안녕~"),
    ("2~3km의", "이 ~ 삼 킬로미터의"),
])
def test_tilde_range(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    result = normalizer.normalize_with_mapping(written)
    assert result.output_text == spoken
    if "부터" in spoken:
        expected = [("~", "부터")] * spoken.count("부터")
        assert [(m.input_text, m.output_text) for m in result.mappings if m.token_type == "punctuation"] == expected


@pytest.mark.parametrize("written, spoken", [
    ("6cmX6cm", "육 센티미터 곱하기 육 센티미터"),
    ("56mmX56mm", "오십육 밀리미터 곱하기 오십육 밀리미터"),
    ("36mm*24mm", "삼십육 밀리미터 곱하기 이십사 밀리미터"),
    ("3136 mm2", "삼천백삼십육 제곱밀리미터"),
    ("6cm", "육 센티미터"),
])
def test_measure_dimensions(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    result = normalizer.normalize_with_mapping(written)
    assert result.output_text == spoken
    assert [(m.input_text, m.output_text) for m in result.mappings] == [(written, spoken)]


@pytest.mark.parametrize("written, spoken", [
    ("25℃", "이십오 도"),
    ("-5℃", "마이너스 오 도"),
    ("25.5°C의", "이십오점오 도의"),
    ("25°", "이십오 도"),
    ("5㎏", "오 킬로그램"),
    ("100mg나", "백 밀리그램이나"),
    ("60㎡", "육십 제곱미터"),
    ("60m²", "육십 제곱미터"),
    ("3m2", "삼 제곱미터"),
    ("3m3", "삼 세제곱미터"),
    ("15cm2", "십오 제곱센티미터"),
    ("3m", "삼 미터"),
    ("100kcal", "백 킬로칼로리"),
    ("5,000mAh", "오천 밀리암페어시"),
    ("3.5kWh", "삼점오 킬로와트시"),
    ("2.4GHz", "이점사 기가헤르츠"),
    ("16GB", "십육 기가바이트"),
    ("512MB/s", "오백십이 메가바이트 퍼 초"),
    ("120Mbps", "백이십 메가비피에스"),
    ("3MBA", "삼 MBA"),
    ("5G", "오 G"),
])
def test_symbol_units(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("7.75kg나", "칠점칠오 킬로그램이나"),
    ("7.75kg", "칠점칠오 킬로그램"),
    ("2kg이나", "이 킬로그램이나"),
    ("3km나", "삼 킬로미터나"),
    ("60km/h나", "육십 킬로미터 퍼 시간이나"),
    ("83km/h의", "팔십삼 킬로미터 퍼 시간의"),
])
def test_measure_particle(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("1명이", "한명이"),
    ("4명이", "네명이"),
    ("1명", "한명"),
    ("220명이", "이백이십 명이"),
    ("2시간 만에", "두시간 만에"),
    ("12시간", "열두시간"),
    ("102시간", "백이 시간"),
    ("2시", "두시"),
    ("2", "이"),
    ("20개", "스무개"),
    ("110개", "백십 개"),
    ("120개", "백이십 개"),
    ("121개", "백이십일 개"),
    ("220명", "이백이십 명"),
    ("520개", "오백이십 개"),
    ("1020개", "천이십 개"),
    ("1,020개", "천이십 개"),
    ("1 20개", "일 스무개"),
    ("20개21명", "스무개 스물한명"),
    ("21개", "스물한개"),
    ("20", "이십"),
    ("20번째", "스무번째"),
    ("5번째에", "다섯번째에"),
])
def test_native_counters(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("3개를", "세개를"),
    ("2명은", "두명은"),
    ("사진 3장을", "사진 세장을"),
    ("5개가", "다섯개가"),
    ("2명의 학생", "두명의 학생"),
    ("20개씩", "스무개씩"),
    ("3살짜리", "세살짜리"),
    ("10명당 1명", "열명당 한명"),
    ("1시간째", "한시간째"),
    ("3시간만에", "세시간만에"),
    ("40개씩", "사십 개씩"),
    ("3개월", "삼 개월"),
    ("5개국", "오 개국"),
    ("5개과", "오 개과"),
    ("5개의원", "오 개의원"),
    ("2시간표", "이 시간표"),
    ("3살로", "세살로"),
    ("2벌로", "두벌로"),
    ("2벌으로", "이 벌으로"),
    ("3권으로", "세권으로"),
    ("학생 2명이, 교사 3명이 왔다.", "학생 두명이, 교사 세명이 왔다."),
    ("2명이.", "두명이."),
    ("2명이!", "두명이!"),
    ("3개를, 4개를 샀다.", "세개를, 네개를 샀다."),
    ("5개의원.", "오 개의원."),
    ("2명(남)", "두명 (남)"),
    ("2명이(남)", "두명이 (남)"),
])
def test_native_counters_with_ending(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("3-4명", "세명에서 네명"),
    ("1~2명", "한명에서 두명"),
    ("3-4명이 왔다", "세명에서 네명이 왔다"),
    ("1-2시간", "한시간에서 두시간"),
    ("3-4살짜리", "세살에서 네살짜리"),
    ("30-50명", "서른명에서 오십 명"),
    ("1,000~2,000명", "천 명에서 이천 명"),
    ("10-20분", "십분에서 이십분"),
    ("5-10초", "오초에서 십초"),
    ("3-4개월간", "삼 개월에서 사 개월간"),
    ("3-4명, 5-6명이", "세명에서 네명, 다섯명에서 여섯명이"),
    ("(3-4명)", "왼쪽 괄호 세명에서 네명 오른쪽 괄호"),
    ("「3-4권」", "「 세권에서 네권 」"),
    ("제3-4장을", "제 삼 마이너스 사 장을"),
    ("제 3-4장을", "제 삼 마이너스 사 장을"),
    ("제1~3권을", "제 일 ~ 삼 권을"),
    ("1-2-3명", "일 마이너스 이 마이너스 세명"),
    ("A1-2명", "A 일 마이너스 두명"),
    ("-3-4명", "마이너스 삼 마이너스 네명"),
    ("1.5-2시간", "일점오 마이너스 두시간"),
    ("3-4개국", "삼 마이너스 사 개국"),
    ("20~30대", "이십 ~ 삼십 대"),
])
def test_counter_range(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.verbalize(normalizer.tag(written)) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("8월 5일 공연 중", "팔월 오일 공연 중"),
    ("3월 10일 화산의", "삼월 십일 화산의"),
    ("8월 5일 화", "팔월 오일 화요일"),
    ("8월 5일(화)", "팔월 오일 화요일"),
])
def test_word_after_date(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("7척의 배", "일곱척의 배"),
    ("7척의 배.", "일곱척의 배."),
    ("2척의 배가", "두척의 배가"),
    ("12척의 선박을", "열두척의 선박을"),
    ("107척의 배", "백칠 척의 배"),
    ("6척의 키", "육 척의 키"),
    ("7척의 배경", "칠 척의 배경"),
    ("7척", "칠 척"),
    ("7척의", "칠 척의"),
    ("7척의 배는", "일곱척의 배는"),
    ("7척의 선박은", "일곱척의 선박은"),
    ("39척의 배", "서른아홉척의 배"),
    ("40척의 배", "사십 척의 배"),
])
def test_ship_counter(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken
    assert normalizer.verbalize(normalizer.tag(written)) == spoken


@pytest.mark.parametrize("written, spoken, cardinal_input, cardinal_output", [
    ("7척의 배", "일곱척의 배", "7척의", "일곱척의"),
    ("2척의 배가", "두척의 배가", "2척의", "두척의"),
    ("12척의 선박을", "열두척의 선박을", "12척의", "열두척의"),
])
def test_ship_counter_mapping(normalizer, written, spoken, cardinal_input, cardinal_output):
    result = normalizer.normalize_with_mapping(written, include_identity=True)
    assert result.output_text == spoken
    cardinal, = [mapping for mapping in result.mappings if mapping.token_type == "cardinal"]
    assert cardinal.kind == "replace"
    assert cardinal.input_text == cardinal_input
    assert cardinal.output_text == cardinal_output
    assert written[cardinal.input_start:cardinal.input_end] == cardinal_input
    assert spoken[cardinal.output_start:cardinal.output_end] == cardinal_output
    word, = [mapping for mapping in result.mappings if mapping.token_type == "word"]
    assert word.kind == "equal"
    assert word.input_text == word.output_text == written[cardinal.input_end + 1:]


@pytest.mark.parametrize("written, spoken", [
    ("제3장을 읽다", "제 삼 장을 읽다"),
    ("제2권의 제목", "제 이 권의 제목"),
    ("제3장", "제 삼 장"),
    ("제 3장을 읽다", "제 삼 장을 읽다"),
    ("제1장과 제2장을", "제 일 장과 제 이 장을"),
    ("사진 3장을", "사진 세장을"),
    ("(제3장을)", "(제 삼 장을)"),
    ("제3병원", "제 삼 병원"),
    ("문제 3개를", "문제 세개를"),
    ("문제 40장을", "문제 사십 장을"),
    ("어제 3장을", "어제 세장을"),
    ("제 2명의 친구", "제 두명의 친구"),
    ("제1권·제2권의 제목", "제 일 권·제 이 권의 제목"),
    ("제1장·제2장을", "제 일 장·제 이 장을"),
    ("제1장,제2장,제3장을", "제 일 장,제 이 장,제 삼 장을"),
    ("제1장, 제2장을", "제 일 장, 제 이 장을"),
    ("제 1장·제 2장을", "제 일 장·제 이 장을"),
    ("「제1장」·「제2장」을", "「제 일 장」·「제 이 장」을"),
    ("사과·제2권의", "사과·제 이 권의"),
    ("제1권·2권의 제목", "제 일 권· 이 권의 제목"),
    ("제1·2권의 제목", "제 일 · 이 권의 제목"),
    ("제1 및 2권의 제목", "제 일 및 이 권의 제목"),
    ("제1, 2 및 3장을 읽다", "제 일, 이 및 삼 장을 읽다"),
    ("제1 또는 2장을", "제 일 또는 이 장을"),
    ("제1장 내지 3장을", "제 일 장 내지 삼 장을"),
    ("제1 ~ 3장을 읽다", "제 일 ~ 삼 장을 읽다"),
    ("제1장 ~3장을", "제 일 장 ~ 삼 장을"),
    ("제1〜3장을 읽다", "제 일 부터 삼 장을 읽다"),
    ("제1장 〜 3장을", "제 일 장 부터 삼 장을"),
    ("제1–3장을 읽다", "제 일 – 삼 장을 읽다"),
    ("제1- 3장을", "제 일 마이너스 삼 장을"),
    ("사진 1장 및 2장을", "사진 한장 및 두장을"),
    ("사진 1장 ~ 3장을", "사진 한장 ~ 세장을"),
    ("제1~3권을", "제 일 ~ 삼 권을"),
    ("제1-3장을", "제 일 마이너스 삼 장을"),
    ("제2장, 사진 3장을", "제 이 장, 사진 세장을"),
    ("제1병, 2병원", "제 일 병, 이 병원"),
    ("3개.", "세개."),
    ("제1권과 2권을", "제 일 권과 이 권을"),
    ("제1장과 2장의 내용", "제 일 장과 이 장의 내용"),
    ("제1권과 2권", "제 일 권과 이 권"),
    ("제1권과 2권과 3권을", "제 일 권과 이 권과 삼 권을"),
    ("제 1권과 2권과 3권을", "제 일 권과 이 권과 삼 권을"),
    ("제1권과제2권을", "제 일 권과제 이 권을"),
    ("제1장부터 3장까지", "제 일 장부터 삼 장까지"),
    ("제1권 및 2권의,", "제 일 권 및 이 권의,"),
    ("제1과 2장을", "제 일 과 이 장을"),
    ("제1·제2장을", "제 일 ·제 이 장을"),
    ("제1권과 2장을", "제 일 권과 두장을"),
    ("제1권과 사진 2장을", "제 일 권과 사진 두장을"),
    ("사진 1장과 2장을", "사진 한장과 두장을"),
    ("어제 1권과 2권을", "어제 한권과 두권을"),
    ("어제 1권 및 2권을", "어제 한권 및 두권을"),
    ("어제 1권과 2권을.", "어제 한권과 두권을."),
    ("책 제 1권과 2권을.", "책 제 일 권과 이 권을."),
    ("2명이,제2권의", "두명이,제 이 권의"),
])
def test_ordinal_reference_before_counter(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("4,892m입니다.", "사천팔백구십이 미터입니다."),
    ("4,892m입니다", "사천팔백구십이 미터입니다"),
    ("2kg입니다", "이 킬로그램입니다"),
])
def test_measure_copula(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("6월에서", "유월에서 "),
    ("10월에서", "시월에서 "),
])
def test_month_with_particle(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("8시까지", "여덟시까지"),
    ("10시까지", "열시까지"),
    ("12시까지", "열두시까지"),
    ("19시까지", "십구시까지"),
    ("오후 6시까지", "오후 여섯시까지"),
])
def test_hour_until(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.verbalize(normalizer.tag(written)) == spoken
    result = normalizer.normalize_with_mapping(written)
    assert result.output_text == spoken
    assert result.mappings[0].input_text == written


@pytest.mark.parametrize("written, spoken", [
    ("25시까지", "이십오 시까지"),
    ("110시까지", "백십 시까지"),
])
def test_hour_until_does_not_split_numbers(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("COVID-19", "COVID 십구"),
    ("Il-76은", "Il 칠십육 은"),
    ("HJR-3은", "HJR 삼 은"),
    ("COVID -19", "COVID 마이너스 십구"),
    ("ROE-3%", "ROE 마이너스 삼 퍼센트"),
])
def test_hyphenated_names(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("9.11테러는", "구일일 테러는"),
    ("9.11 테러", "구일일 테러"),
    ("9.11", "구점일일"),
    ("9.11%", "구점일일 퍼센트"),
    ("19.11테러", "십구점일일 테러"),
    ("2001.9.11테러", "이천일년 구월 십일일 테러"),
])
def test_september_11(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("1/4분기", "일사분기"),
    ("2/4분기", "이사분기"),
    ("3/4분기", "삼사분기"),
    ("3/4분기와", "삼사분기와"),
    ("4/4분기", "사사분기"),
    ("3/4", "사분의 삼"),
    ("13/4분기", "사분의 십삼 분기"),
])
def test_calendar_quarter(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("오후 10 - 11시", "오후 열시에서 열한시"),
    ("오전 9-10시", "오전 아홉시에서 열시"),
    ("13 - 14시", "십삼시에서 십사시"),
])
def test_hour_range(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    result = normalizer.normalize_with_mapping(written)
    assert result.output_text == spoken
    assert result.mappings[0].input_text == written


@pytest.mark.parametrize("written, spoken", [
    ("10 - 11시간이", "십 마이너스 열한시간이"),
    ("110 - 11시", "백십 마이너스 열한시"),
    ("10 - 11", "십 마이너스 십일"),
])
def test_hour_range_boundaries(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("요한계시록 15장 5절", "요한계시록 십오장 오절"),
    ("15장 5절대로", "십오장 오절대로"),
    ("115장 12절", "백십오장 십이절"),
    ("15장", "열다섯장"),
    ("4장", "네장"),
    ("15장 5개", "열다섯장 다섯개"),
    ("15장 5절지", "열다섯장 오 절지"),
    ("10015장 5절", "만십오 장 오 절"),
])
def test_chapter_verse(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("address, spoken", [
    ("www.ebs.co.kr", "WWW 점 ebs 닷 씨오 닷 케이알"),
    ("user01@gmail.co.kr", "user영일 골뱅이 gmail 닷 씨오 닷 케이알"),
])
def test_domain_before_particle(normalizer, address, spoken):
    written = address + "에서"
    assert normalizer.normalize(written) == spoken + " 에서"
    result = normalizer.normalize_with_mapping(written)
    assert result.output_text == spoken + " 에서"
    mapping, = result.mappings
    assert mapping.token_type == "electronic"
    assert mapping.input_text == address
    assert mapping.output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("2-5일", "이일에서 오일"),
    ("10-15일", "십일에서 십오일"),
    ("1-31일", "일일에서 삼십일일"),
    ("31-1일", "삼십일일에서 일일"),
    ("02-05일", "이일에서 오일"),
])
def test_day_range(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    result = normalizer.normalize_with_mapping(written)
    assert result.output_text == spoken
    mapping, = result.mappings
    assert mapping.token_type == "date"
    assert mapping.input_text == written
    assert mapping.output_text == spoken


@pytest.mark.parametrize("written, spoken, ranges", [
    ("코스는 보통 2-5일 정도이며", "코스는 보통 이일에서 오일 정도이며",
     [("2-5일", "이일에서 오일")]),
    ("2-5일 7일", "이일에서 오일 칠일",
     [("2-5일", "이일에서 오일"), ("7일", "칠일")]),
    ("7일 2-5일", "칠일 이일에서 오일",
     [("7일", "칠일"), ("2-5일", "이일에서 오일")]),
    ("2-5일 및 7-9일", "이일에서 오일 및 칠일에서 구일",
     [("2-5일", "이일에서 오일"), ("7-9일", "칠일에서 구일")]),
])
def test_day_range_context(normalizer, written, spoken, ranges):
    assert normalizer.normalize(written) == spoken
    result = normalizer.normalize_with_mapping(written)
    assert result.output_text == spoken
    assert [(m.input_text, m.output_text) for m in result.mappings if m.token_type == "date"] == ranges


@pytest.mark.parametrize("written, spoken", [
    ("102-5일", "백이 마이너스 오일"),
    ("912-5일", "구백십이 마이너스 오일"),
    ("2-5일정", "이 마이너스 오 일정"),
    ("2-5", "이 마이너스 오"),
])
def test_day_range_boundaries(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("1995-1996년", "천구백구십오년부터 천구백구십육년 "),
    ("2000-2001년", "이천년부터 이천일년 "),
])
def test_year_range(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    result = normalizer.normalize_with_mapping(written)
    assert result.output_text == spoken
    mapping, = result.mappings
    assert mapping.token_type == "date"
    assert mapping.input_text == written


@pytest.mark.parametrize("written", ["11995-1996년", "1995-1996", "1995-1996년대"])
def test_year_range_boundaries(normalizer, written):
    assert "년부터" not in normalizer.normalize(written)
    assert "년부터" not in normalizer.normalize_with_mapping(written).output_text


@pytest.mark.parametrize("written, spoken", [
    ("1:2로 패하며", "일 대 이로 패하며"),
    ("0:3으로 패했다.", "영 대 삼으로 패했다."),
    ("1:2", "한시 이분"),
    ("1:2로 변경", "한시 이분 로 변경"),
    ("1:2로 패키지를", "한시 이분 로 패키지를"),
])
def test_match_score(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken


@pytest.mark.parametrize("written, spoken", [
    ("1588-1234", "일오팔팔 일이삼사"),
    ("1577-0000", "일오칠칠 영영영영"),
    ("1588-1588", "일오팔팔 일오팔팔"),
    ("문의: 1588-1234.", "문의: 일오팔팔 일이삼사."),
    ("고객센터 1588-1234로", "고객센터 일오팔팔 일이삼사 로"),
    ("1588-1234, 1577-0000", "일오팔팔 일이삼사, 일오칠칠 영영영영"),
    ("1588-1234,1577-0000", "일오팔팔 일이삼사, 일오칠칠 영영영영"),
    ("1588-1234·1577-0000", "일오팔팔 일이삼사 · 일오칠칠 영영영영"),
    ("02-1588-1234,3", "영이 일오팔팔 일이삼사, 삼"),
    ("1800-1900", "천팔백 마이너스 천구백"),
    ("1800-1900년", "천팔백년부터 천구백년 "),
    ("1234-5678", "천이백삼십사 마이너스 오천육백칠십팔"),
    ("21588-1234", "이만천오백팔십팔 마이너스 천이백삼십사"),
    ("1588-12345", "천오백팔십팔 마이너스 만이천삼백사십오"),
    ("2-1588-1234", "이 마이너스 천오백팔십팔 마이너스 천이백삼십사"),
    ("1588-1234-5678-9012", "신용카드 일오팔팔 일이삼사 오육칠팔 구영일이"),
])
def test_service_number(normalizer, written, spoken):
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written).output_text == spoken
