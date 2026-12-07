# Copyright (c) 2024 Xingchen Song (sxc19@tsinghua.org.cn)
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

import pytest

from tn.english.normalizer import Normalizer
from tn.english.rules.date import Date
from tn.english.rules.punctuation import Punctuation
from tn.english.rules.serial import Serial
from tn.english.test.utils import parse_test_case
from tn.token_parser import TokenParser


@pytest.fixture(scope="module")
def normalizer(shared_pipeline):
    return shared_pipeline(Normalizer)


class TestNormalizer:

    cases = parse_test_case("data/normalizer.txt")

    @pytest.mark.parametrize("written, spoken", cases)
    def test_normalizer(self, normalizer, written, spoken):
        assert normalizer.normalize(written) == spoken

    def test_normalize_with_mapping_uses_full_stream_spacing(self, normalizer):
        result = normalizer.normalize_with_mapping("I have 23 apples", include_identity=True)

        assert result.output_text == "I have twenty three apples"
        assert [mapping.input_text for mapping in result.mappings] == ["I", "have", "23", "apples"]
        assert [mapping.output_text for mapping in result.mappings] == ["I", "have", "twenty three", "apples"]
        cardinal = result.mappings[2]
        assert cardinal.token_type == "cardinal"
        assert (cardinal.input_start, cardinal.input_end) == (7, 9)
        assert (cardinal.output_start, cardinal.output_end) == (7, 19)

    def test_normalize_with_mapping_preserves_punctuation_adjacency(self, normalizer):
        result = normalizer.normalize_with_mapping("Hello, world!", include_identity=True)

        assert result.output_text == "Hello, world!"
        assert [mapping.input_text for mapping in result.mappings] == ["Hello", ", ", "world", "!"]
        assert [mapping.output_text for mapping in result.mappings] == ["Hello", ", ", "world", "!"]
        assert [(mapping.output_start, mapping.output_end) for mapping in result.mappings] == [
            (0, 5),
            (5, 7),
            (7, 12),
            (12, 13),
        ]

    @pytest.mark.parametrize("written, spoken", [
        ("It costs $18.50.", "It costs eighteen dollars fifty cents."),
        ("It costs $18.05.", "It costs eighteen dollars five cents."),
        ("It costs $7.25.", "It costs seven dollars twenty five cents."),
        ("There are 1,022 items.", "There are one thousand and twenty two items."),
    ])
    def test_issue_406_in_sentence_context(self, normalizer, written, spoken):
        assert normalizer.normalize(written) == spoken

    def test_cardinal_default_is_independent_of_sentence_context(self, normalizer):
        # The old spoken-field tagger exposed a whole-sentence shortest-path
        # tie: the same 256 selected different verbalizations in two fixtures.
        # Raw fields leave the locally weighted with-and default to verbalization.
        assert normalizer.normalize("number 256") == "number two hundred and fifty six"
        assert normalizer.normalize("before number 256 after") == "before number two hundred and fifty six after"

    @pytest.mark.parametrize(
        "written, token_type, expected_fields",
        [
            ("23", "cardinal", {
                "integer": "23"
            }),
            ("2024-05-06", "date", {
                "year": "2024",
                "month": "05",
                "day": "06"
            }),
            ("2:00", "time", {
                "hours": "2",
                "minutes": "00",
            }),
            ("03:43 p.m.", "time", {
                "hours": "03",
                "minutes": "43",
                "suffix": "p.m."
            }),
            ("$12.05", "money", {
                "currency_maj": "$",
                "integer_part": "12",
                "fractional_part": "05"
            }),
            ("$1", "money", {
                "currency_maj": "$",
                "integer_part": "1",
            }),
            ("$1.00", "money", {
                "currency_maj": "$",
                "integer_part": "1",
                "fractional_part": "00",
            }),
            ("$1.2000", "money", {
                "currency_maj": "$",
                "integer_part": "1",
                "fractional_part": "2000",
            }),
            ("31.990 billion", "decimal", {
                "integer_part": "31",
                "fractional_part": "990",
                "quantity": "billion",
            }),
            ("3/4", "fraction", {
                "numerator": "3",
                "denominator": "4"
            }),
            ("¾", "fraction", {
                "value": "¾"
            }),
            ("cdf1@abc.edu", "electronic", {
                "username": "cdf1",
                "domain": "abc.edu"
            }),
            ("123-123-5678-1", "telephone", {
                "number_part": "123-123-5678-",
                "extension": "1"
            }),
            ("A-123", "serial", {
                "name": "A-123"
            }),
        ],
    )
    def test_semantic_tags_preserve_written_fields(self, normalizer, written, token_type, expected_fields):
        parser = TokenParser("en_tn")
        parser.parse(normalizer.tag(written))

        assert len(parser.tokens) == 1
        token = parser.tokens[0]
        assert token.name == token_type
        for key, value in expected_fields.items():
            assert token.members[key] == value

    @pytest.mark.parametrize(
        "written, spoken, token_type",
        [
            ("23", "twenty three", "cardinal"),
            ("2024-05-06", "the sixth of may twenty twenty four", "date"),
            ("03:43 p.m.", "three forty three PM", "time"),
            ("$12.05", "twelve dollars five cents", "money"),
            ("$18.50", "eighteen dollars fifty cents", "money"),
            ("$1.01", "one dollar one cent", "money"),
            ("$0.05", "five cents", "money"),
            ("$0.01", "one cent", "money"),
            ("$0.00", "zero dollars", "money"),
            ("$1.00", "one dollar", "money"),
            ("$1.2000", "one point two dollars", "money"),
            ("31.990 billion", "thirty one point nine nine oh billion", "decimal"),
            ("3/4", "three quarters", "fraction"),
            ("1,000", "one thousand", "cardinal"),
            ("1,022", "one thousand and twenty two", "cardinal"),
            ("¾", "three quarters", "fraction"),
        ],
    )
    def test_mapping_covers_semantic_rules_and_unicode(self, normalizer, written, spoken, token_type):
        result = normalizer.normalize_with_mapping(written, include_identity=True)

        assert result.output_text == spoken
        assert len(result.mappings) == 1
        mapping = result.mappings[0]
        assert mapping.token_type == token_type
        assert mapping.input_text == written
        assert mapping.output_text == spoken
        assert (mapping.input_start, mapping.input_end) == (0, len(written))
        assert (mapping.output_start, mapping.output_end) == (0, len(spoken))


@pytest.mark.parametrize(
    "rule_type,written,spoken,fields",
    [
        (Punctuation, '<">', '<">', {"v": '<">'}),
        (Punctuation, r'<a\\b>', r'<a\\b>', {"v": r'<a\\b>'}),
        (Serial, 'a"^2', 'a" squared', {"name": 'a"^2'}),
        (Date, 'Jan" 5', "the fifth of january", {"month": 'Jan"', "day": "5"}),
    ],
)
def test_escaped_rule_fields_round_trip_and_map(written, spoken, fields, rule_type):
    rule = rule_type()
    tagged = rule.tag(written)
    parser = rule.token_parser()
    parser.parse(tagged)

    assert len(parser.tokens) == 1
    for key, value in fields.items():
        assert parser.tokens[0].members[key] == value
    assert rule.verbalize(tagged) == spoken
    result = rule.normalize_with_mapping(written, include_identity=True)
    assert result.output_text == spoken
    assert [(mapping.input_text, mapping.output_text) for mapping in result.mappings] == [(written, spoken)]


@pytest.mark.parametrize(
    "written,spoken",
    [('<">', '<">'), (r'<a\\b>', r'<a\\b>'), ('a"^2', 'a" squared'), ('Jan" 5', "the fifth of january")],
)
def test_escaped_fields_work_in_full_pipeline(normalizer, written, spoken):
    tagged = normalizer.tag(written)
    parser = normalizer.token_parser()
    parser.parse(tagged)

    assert normalizer.verbalize(tagged) == spoken
    assert normalizer.normalize(written) == spoken
    assert normalizer.normalize_with_mapping(written, include_identity=True).output_text == spoken
