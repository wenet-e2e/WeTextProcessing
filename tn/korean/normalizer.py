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

from pynini import difference
from pynini.lib.pynutil import add_weight

from tn.korean.rules import date, fraction, measure, money, time
from tn.korean.rules.cardinal import Cardinal
from tn.korean.rules.date import Date
from tn.korean.rules.decimal import Decimal
from tn.korean.rules.electronic import Electronic
from tn.korean.rules.fraction import Fraction
from tn.korean.rules.measure import Measure
from tn.korean.rules.money import Money
from tn.korean.rules.ordinal import Ordinal
from tn.korean.rules.punctuation import Punctuation
from tn.korean.rules.telephone import Telephone
from tn.korean.rules.time import Time
from tn.korean.rules.whitelist import WhiteList
from tn.korean.rules.word import Word
from tn.processor import Processor, RuleSpec

TOKEN_ORDERS = {}
for _module in (date, fraction, measure, money, time):
    TOKEN_ORDERS.update(_module.TOKEN_ORDER)


class Normalizer(Processor):

    def __init__(self, cache_dir=None, overwrite_cache=False):
        super().__init__(name="ko_normalizer", token_orders=TOKEN_ORDERS)
        self.build_fst("ko_tn", cache_dir, overwrite_cache, {})

    def build_tagger_and_verbalizer(self):
        cardinal = Cardinal()
        decimal = Decimal(cardinal)
        fraction = Fraction(cardinal)
        word = Word()
        calendar = Date(cardinal)
        clock = Time(cardinal)
        rules = (
            RuleSpec(cardinal, 1.1),
            RuleSpec(calendar, 1.1),
            RuleSpec(clock, 1.1),
            RuleSpec(fraction, 1.0),
            RuleSpec(Ordinal(cardinal), 1.1),
            RuleSpec(decimal, 1.05),
            RuleSpec(word, 100, verbalize=False),
            RuleSpec(Money(cardinal), 1.1),
            RuleSpec(Measure(cardinal, decimal, fraction), 1.1),
            RuleSpec(Punctuation(), 1.0),
            RuleSpec(WhiteList(cardinal), 1.1),
            RuleSpec(Telephone(), 1.1),
            RuleSpec(Electronic(cardinal), 1.11),
        )
        comma_number = self.VSIGMA + "," + self.VSIGMA
        cardinal_tagger = add_weight(cardinal.tagger, 1.1)
        grouped = (comma_number @ cardinal_tagger).optimize()
        regular = self.tagger_union([spec for spec in rules if spec.rule is not cardinal])
        native = cardinal.input_projection(cardinal.native)
        native_counter = native + cardinal.counters
        counter = (native_counter @ cardinal_tagger).optimize()
        # The extra cost keeps an ending from being cut out of a longer word, as in 5개의원.
        with_ending = native + cardinal.counters_with_ending
        counter |= add_weight(with_ending @ cardinal_tagger, 0.01).optimize()
        native_counter |= with_ending
        regular |= difference(self.VSIGMA, comma_number | native_counter) @ cardinal_tagger
        bounded = self.input_projection(clock.until | calendar.quarter)
        whole = counter | bounded @ regular
        # Keep the counter as a word here, so 제3병원 does not become 제3병 and 원.
        ending = difference(self.NOT_SPACE, cardinal.brackets).star
        for reference, counters in cardinal.ordinal_reference_taggers:
            whole |= reference + add_weight((counters + ending) @ word.tagger, 100)
        regular = difference(self.VSIGMA, bounded) @ regular
        # Prefer words that end in 제, so 문제 40장을 does not become 문 and 제40장을.
        letter = difference(self.NOT_SPACE, self.DIGIT | self.PUNCT | cardinal.brackets)
        regular |= add_weight((letter.plus + "제") @ word.tagger, 98.5)

        # A grouped number cannot end inside another run of digits.
        nonnumeric_start = ((self.NOT_SPACE - self.DIGIT) + self.VSIGMA) @ regular
        token = regular | grouped + nonnumeric_start
        separator = self.DELETE_EXTRA_SPACE.ques

        # Counters, hours with 까지 and calendar quarters cannot start inside a run of digits.
        digit_end = ((self.VSIGMA + self.DIGIT) @ token).optimize()
        other_end = ((self.VSIGMA + (self.VCHAR - self.DIGIT)) @ token).optimize()
        boundary = other_end + separator | (digit_end | grouped) + self.DELETE_EXTRA_SPACE
        # Require a boundary after 시, 년 or 절 to avoid splitting 시간이, 년대 or 절지.
        standalone = add_weight(clock.hour_range_tagger | calendar.year_range_tagger | cardinal.chapter_verse_tagger, 1.1)
        loop = (whole + separator | standalone + self.DELETE_EXTRA_SPACE | digit_end.star + boundary).star
        tokens = loop + (whole | standalone | digit_end.star + (token | grouped))
        self.tagger = self.DELETE_SPACE + tokens + self.DELETE_SPACE
        self.tagger |= word.add_tokens(word.tag_field("value", self.SPACE.plus))
        self.verbalizer = self.join_tokens(self.verbalizer_union(rules), (word.verbalizer,))
