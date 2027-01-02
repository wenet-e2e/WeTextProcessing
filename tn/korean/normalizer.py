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

from pynini import difference, union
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
        telephone = Telephone()
        whitelist = WhiteList(cardinal)
        marks = Punctuation()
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
            RuleSpec(marks, 1.0),
            RuleSpec(whitelist, 1.1),
            RuleSpec(telephone, 1.1),
            RuleSpec(Electronic(cardinal), 1.11),
        )
        comma_number = self.VSIGMA + "," + self.VSIGMA
        cardinal_tagger = add_weight(cardinal.tagger, 1.1)
        grouped = (comma_number @ cardinal_tagger).optimize()
        regular = self.tagger_union([spec for spec in rules if spec.rule is not cardinal])
        native = cardinal.input_projection(cardinal.native)
        native_counter = native + cardinal.counters
        # Break ties: 2병원 keeps the longer word, while 3개. is a counter and a full stop.
        counter = add_weight(native_counter @ cardinal_tagger, 0.00005).optimize()
        # The extra cost keeps an ending from being cut out of a longer word, as in 5개의원.
        with_ending = native + cardinal.counters_with_ending
        with_ending_tagger = add_weight(with_ending @ cardinal_tagger, 0.01).optimize()
        native_counter |= with_ending
        regular |= difference(self.VSIGMA, comma_number | native_counter) @ cardinal_tagger
        bounded = self.input_projection(clock.until | calendar.quarter)
        # Punctuation ends a counter, as in 2명이. or 2명(남), so it makes up for the costs above.
        punctuation = self.PUNCT + difference(self.NOT_SPACE.star, self.NOT_SPACE.star + "제")
        whole = counter + add_weight(punctuation @ word.tagger, 99.9999).ques | bounded @ regular
        whole |= with_ending_tagger + add_weight(punctuation @ word.tagger, 99.98).ques
        # Keep the counter as a word here, so 제3병원 does not become 제3병 and 원.
        ending = difference(self.NOT_SPACE, cardinal.brackets).star
        for reference, counters in cardinal.ordinal_reference_taggers:
            whole |= reference + add_weight((counters + ending) @ word.tagger, 100)
        whole |= self.ordinal_list(cardinal, word, ending)
        # A separator before the next number also ends a service number, as in 1588-1234,1577-0000.
        whole |= add_weight(telephone.service_tagger, 1.1) + add_weight(union(",", "·") @ word.tagger, 100)
        regular = difference(self.VSIGMA, bounded) @ regular
        # Prefer words that end in 제, so 문제 40장을 does not become 문 and 제40장을.
        letter = difference(self.NOT_SPACE, self.DIGIT | cardinal.marks)
        regular |= add_weight((letter.plus + "제") @ word.tagger, 98.5)

        # A grouped number cannot end inside another run of digits.
        nonnumeric_start = ((self.NOT_SPACE - self.DIGIT) + self.VSIGMA) @ regular
        token = regular | grouped + nonnumeric_start
        separator = self.DELETE_EXTRA_SPACE.ques

        # Counters, hours with 까지 and calendar quarters cannot start inside a run of digits.
        digit_end = ((self.VSIGMA + self.DIGIT) @ token).optimize()
        other_end = ((self.VSIGMA + (self.VCHAR - self.DIGIT)) @ token).optimize()
        boundary = other_end + separator | (digit_end | grouped) + self.DELETE_EXTRA_SPACE
        # Require a boundary after 시, 년, 일 or 절 to avoid splitting 시간이, 년대, 일정 or 절지.
        ranges = clock.hour_range_tagger | calendar.year_range_tagger | calendar.day_range_tagger
        standalone = add_weight(ranges | cardinal.chapter_verse_tagger, 1.1)
        # 척 also measures length, so require a following ship noun.
        ship = "배" + union("가", "를", "는", "와").ques | "선박" + union("이", "을", "은", "과").ques
        ship_word = (ship + self.PUNCT.star) @ word.tagger
        standalone |= add_weight(cardinal.ship_tagger + self.DELETE_EXTRA_SPACE + ship_word, 101.1)
        # Keep ~ literal in ordinal lists such as 제1~3권을.
        integer = cardinal.integer_tagger
        standalone |= add_weight(integer + marks.tilde_tagger + integer, 3.2)
        # A mark may follow a counter range unless more digits do, as in 3-4명,5-6명.
        closing = (cardinal.marks + difference(self.NOT_SPACE, self.DIGIT).star) @ word.tagger
        closing |= add_weight(")" @ whitelist.tagger, -0.001)
        standalone |= add_weight(cardinal.range_tagger, 1.1) + closing.ques
        # Prefer the event name over a decimal only before 테러, including attached particles.
        attack = ("테러" + self.NOT_SPACE.star) @ word.tagger
        standalone |= add_weight(whitelist.september_11_tagger + separator + attack, 101.0)
        # Keep the clock reading unless a loss verb follows the score and its particle.
        loss = union("패하", "패한", "패해", "패했", "패할") + self.NOT_SPACE.star
        standalone |= add_weight(cardinal.score_tagger + self.DELETE_EXTRA_SPACE + (loss @ word.tagger), 101.1)
        # These numbers must not consume part of a longer digit run on either side.
        bounded_number = telephone.exchange_tagger | telephone.service_tagger
        standalone |= add_weight(bounded_number, 1.1) + nonnumeric_start.ques
        loop = (whole + separator | standalone + self.DELETE_EXTRA_SPACE | digit_end.star + boundary).star
        tokens = loop + (whole | standalone | digit_end.star + (token | grouped))
        # 제 before a space is not cut out of a word, so 어제 1권과 2권을 does not become 어 and 제 1권.
        cut = letter + '" } cardinal { ordinal_reference: "제 '
        # Keep a spaced dash between Hangul words as punctuation, as in 대리운반 - 특히.
        hangul = union(*(chr(i) for i in range(ord("가"), ord("힣") + 1))).optimize()
        cut |= hangul + '" }  whitelist { value: "-" }  word { value: "' + hangul
        # Adjacent tags have one space, while an input space adds a second. Reject suffixes of A1~3 or 1~2~3.
        cut |= "} " + (integer + marks.tilde_tagger).project("output")
        # Only an opening bracket may touch a counter range, and after 제 its numbers are ordinal (제 3-4장).
        counter_range = cardinal.range_tagger.copy().project("output")
        cut |= difference(self.VCHAR, cardinal.brackets) + '" } ' + counter_range
        cut |= "} } " + counter_range
        cut |= '"' + cardinal.brackets.ques + '제" }' + self.SPACE.plus + counter_range
        tokens = tokens @ difference(self.VSIGMA, self.VSIGMA + cut + self.VSIGMA)
        self.tagger = self.DELETE_SPACE + tokens + self.DELETE_SPACE
        self.tagger |= word.add_tokens(word.tag_field("value", self.SPACE.plus))
        self.verbalizer = self.join_tokens(self.verbalizer_union(rules), (word.verbalizer,))

    def ordinal_list(self, cardinal, word, ending):
        """Tags ordinals after a mark or a connective, as in 제1권·제2권의, 제1·2권의 or 제1권과 2권의."""

        def tag(text):
            return add_weight(text @ word.tagger, 100)

        space = self.DELETE_EXTRA_SPACE
        units = union("장", "권")
        number = cardinal.integer_tagger
        separator = union("·", "・", "ㆍ", ",", "、", "/", "~", "–", "—")
        particle = union("과", "이나")
        connective = particle | union("이랑", "하고", "부터", "에서")
        conjunction = union("및", "또는", "혹은", "내지")
        between = self.NOT_SPACE.star + cardinal.marks.plus + "제"
        # Cheaper than a word that ends in 제, so 제1권과제2권을 does not read 두권을.
        joined = add_weight((units + connective + "제") @ word.tagger, 98)
        any_link = tag(cardinal.counters + "제" | between) | joined
        unit_link = tag(units + "제" | between) | joined

        def last(counters):
            # The last word leaves a trailing separator, connective or 제 to the next item, if there is one.
            trailing = self.NOT_SPACE.star + separator | connective
            word_only = (counters + difference(ending, trailing | self.NOT_SPACE.star + "제")) @ word.tagger
            return word_only | add_weight((counters + (ending @ trailing)) @ word.tagger, 99.9)

        # A shared 제 and a space after 제 are accepted only before 장 and 권.
        shared = tag(units.ques + separator) + space.ques + number
        # Counters take 과 and 이나 at no cost, so a list of 권과 must not cost more than 두권과.
        shared |= ((units + particle) @ word.tagger | tag(units.ques + connective)) + space.ques + number
        # The unit may appear only on the last item (제1, 2 및 3장을).
        unit = (units @ word.tagger).ques
        shared |= unit + space + tag(conjunction) + space + number
        # A space before the mark makes it a separate token. Keep the spoken range marker 〜.
        shared |= unit + space + tag(separator) + space.ques + number
        shared |= unit + space.ques + ("〜" @ Punctuation().tagger) + space.ques + number
        minus = ("-" + self.DELETE_SPACE + self.VSIGMA) @ cardinal.minus_tagger
        shared |= unit + space.ques + minus
        to_unit = shared | any_link + space + number
        unit_to_unit = shared | unit_link + space + number
        to_any = any_link + number | to_unit + unit_to_unit.star + unit_link + number
        last_unit = last(units)
        after_any = to_any.star + (last(cardinal.counters) | to_unit + unit_to_unit.star + last_unit)
        after_unit = unit_to_unit.star + (last_unit | unit_link + number + after_any)

        # A single reference is tagged by the caller, so 제 here needs a second item or a mark before it.
        attached, spaced = (reference for reference, _ in cardinal.ordinal_reference_taggers)
        marked = tag((self.NOT_SPACE - self.DIGIT).star + cardinal.marks.plus + "제")
        # Keep a counter whole before the mark, as in 2명이, 제2권의 without the space.
        marked |= add_weight((cardinal.marks.plus + "제") @ word.tagger, 99.98)
        items = attached + (any_link + number + after_any | to_unit + after_unit)
        items |= spaced + (unit_link + number + after_any | unit_to_unit + after_unit)
        items |= marked + (number + after_any | space + number + after_unit)
        # 제 carries over a connective only to the same unit, so 제1권과 2장을 keeps 두장을.
        gap = (connective | self.SPACE.plus + conjunction) + self.SPACE.star + self.DIGIT.plus
        mismatch = self.VSIGMA + ("장" + gap + "권" | "권" + gap + "장") + self.VSIGMA
        return (difference(self.VSIGMA, mismatch) @ items).optimize()
