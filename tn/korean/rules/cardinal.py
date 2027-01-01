# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

import pynini
from pynini.lib.pynutil import delete, insert

from tn.processor import Processor
from tn.utils import get_abs_path


class Cardinal(Processor):

    def __init__(self):
        super().__init__("cardinal", token_orders={})
        self.build_graphs()
        self.build_tagger()
        self.build_verbalizer()

    def build_graphs(self):
        digit = pynini.string_file(get_abs_path("korean/data/number/digit.tsv"))
        zero = pynini.string_file(get_abs_path("korean/data/number/zero.tsv"))
        tens = pynini.string_file(get_abs_path("korean/data/number/tens.tsv"))
        other_digit = (self.DIGIT - pynini.union("0", "1")) @ digit
        small = digit | tens + (digit | delete("0"))
        hundred = (pynini.cross("1", "백") | other_digit + insert("백")) + (
            delete("0").star | delete("0").star + small)
        thousand = (pynini.cross("1", "천") | other_digit + insert("천")) + (
            delete("0").star | hundred | delete("0").star + small)
        small = (small | self.DIGIT**3 @ hundred | self.DIGIT**4 @ thousand).optimize()
        self.chapter_verse = small + "장" + self.DELETE_EXTRA_SPACE + small + "절" + pynini.accep("대로").ques
        point = zero | digit
        self.score = point + pynini.cross(":", " 대 ") + point + pynini.union("로", "으로")
        padded = (self.DIGIT**4 @ (delete("0").star + small)).optimize()

        # Each four-digit block is consumed once; zero blocks omit their scale.
        # Unlike arbitrary whole-value swaps, this is a finite positional graph.
        scales = ["", "만", "억", "조", "경"]
        forms = [small, zero]
        lower = pynini.accep("")
        for index, scale in enumerate(scales):
            if index:
                top = small + insert(scale)
                if scale == "만":
                    top = (pynini.difference(self.input_projection(small), "1") @ small) + insert(scale)
                    top |= pynini.cross("1", "만")
                if index == 4:
                    top = self.DIGIT @ top
                forms.append(top + lower)
            block = padded + insert(scale) | delete("0000")
            lower = block + lower
        number = pynini.union(*forms).optimize()
        grouped = self.DIGIT ** (1, 3) + (delete(",") + self.DIGIT ** 3).plus
        self.graph = (number | grouped @ number).optimize()
        self.digits = (digit | zero).optimize()
        native_ones = pynini.string_file(get_abs_path("korean/data/number/native_ones.tsv"))
        native_tens = pynini.string_file(get_abs_path("korean/data/ordinal/tens.tsv"))
        native_prefix = pynini.string_file(get_abs_path("korean/data/ordinal/tens_prefix.tsv"))
        self.native = (native_ones | native_tens | native_prefix + native_ones).optimize()
        self.counters = pynini.string_file(get_abs_path("korean/data/number/counter_suffix.tsv"))
        # Particles agree with the final sound, which keeps 5개과 (departments) out.
        after_vowel = pynini.union("개", "마리", "송이", "포기", "자루", "채", "켤레", "그루")
        after_liquid = pynini.union("살", "벌")
        after_consonant = pynini.difference(self.counters, after_vowel)
        ending = pynini.union("씩", "당", "째", "짜리", "쯤", "마다", "의", "만", "만에", "까지", "밖에")
        self.counters_with_ending = (
            self.counters + ending
            | after_vowel + pynini.union("를", "는", "가", "와", "나", "로")
            | after_consonant + pynini.union("을", "은", "이", "과", "이나")
            | after_liquid + "로"
            | pynini.difference(after_consonant, after_liquid) + "으로").optimize()
        self.counter_range = self.range_graph(ending)
        # 제 makes a number ordinal, so 제3장을 is Sino-Korean while 사진 3장을 is native.
        self.brackets = pynini.union("(", pynini.escape("["), "「", "『", "《", "〈", "“", "‘")
        self.marks = self.PUNCT | self.brackets | pynini.union(
            "·", "・", "ㆍ", "、", "〜", "–", "—", "…", "」", "』", "》", "〉", "”", "’")
        self.ordinal_reference = (
            self.brackets.ques + pynini.accep("제") + (insert(" ") | " ") + self.graph).optimize()
        self.sign = pynini.string_map([("-", "마이너스 "), ("+", ""), ("(", "마이너스 ")])
        self.sign_tagger = self.tag_field("negative", pynini.union("-", "+")) + insert(" ")
        self.sign_verbalizer = self.verbalize_field("negative", self.sign) + delete(" ")
        self.signals = pynini.union("번호는", "번호가", "번호를", "연락처는", "연락처가", "연락처를")
        separator = delete(pynini.union("-", ".", " ")).ques
        self.serial = ((self.digits + separator)**2 + self.digits + (separator + self.digits).star).optimize()

    def range_graph(self, ending):
        """Reads both ends of a range with the unit, as in 3-4명 or 10~20분."""
        hyphen = pynini.union("-", "~")
        sino = pynini.difference(self.input_projection(self.graph), self.input_projection(self.native)) @ self.graph
        number = self.native | sino + insert(" ")
        forms = []
        for counter in self.input_projection(self.counters).paths().istrings():
            counters = (counter + self.VSIGMA) @ (self.counters | self.counters_with_ending)
            forms.append(number + pynini.cross(hyphen, counter + "에서 ") + number + counters)
        # Minutes, seconds and months take Sino-Korean numerals.
        vowel_particle = pynini.union("를", "는", "가", "와", "나", "로")
        consonant_particle = pynini.union("을", "은", "이", "과", "이나", "으로")
        for unit, space, particle in (("분", "", consonant_particle), ("초", "", vowel_particle),
                                      ("개월", " ", consonant_particle)):
            value = self.graph + insert(space)
            counters = unit + (ending | "간" | particle).ques
            forms.append(value + pynini.cross(hyphen, unit + "에서 ") + value + counters)
        return pynini.union(*forms).optimize()

    def build_tagger(self):
        integer = self.tag_field("integer", self.graph)
        signed = self.sign_tagger.ques + integer
        self.integer_tagger = self.add_tokens(integer)
        self.minus_tagger = self.add_tokens(self.tag_field("negative", pynini.accep("-")) + insert(" ") + integer)
        parens = self.tag_field("negative", pynini.accep("(")) + insert(" ") + delete(" ").star
        parens += integer + delete(" ").star + delete(")")
        counters = self.counters | self.counters_with_ending
        native = self.tag_field("integer", self.native) + insert(" ")
        counter = native + self.tag_field("counter", counters)
        self.ship_tagger = self.add_tokens(native + self.tag_field("counter", pynini.accep("척의")))
        serial = self.tag_field("signal", self.signals) + self.DELETE_SPACE + insert(" ")
        serial += self.tag_field("serial", self.serial)
        self.score_tagger = self.add_tokens(self.tag_field("score", self.score))
        self.range_tagger = self.add_tokens(self.tag_field("range", self.counter_range))
        self.chapter_verse_tagger = self.add_tokens(self.tag_field("chapter_verse", self.chapter_verse))
        # A space after 제 is common before 장 and 권; elsewhere it may be "my" (제 2명의 친구).
        digits = self.input_projection(self.graph)
        attached = self.add_tokens(self.tag_field("ordinal_reference", self.brackets.ques + "제" + digits))
        spaced = self.add_tokens(self.tag_field("ordinal_reference", self.brackets.ques + "제 " + digits))
        self.ordinal_reference_taggers = (
            (attached, self.counters), (spaced, pynini.union("장", "권")))
        self.tagger = self.add_tokens(signed | parens | counter | serial)

    def build_verbalizer(self):
        integer = self.verbalize_field("integer", self.graph)
        counter = self.verbalize_field("integer", self.native) + self.verbalize_field(
            "counter", self.counters | self.counters_with_ending | "척의", leading_space=True)
        serial = self.verbalize_field("signal", self.signals) + insert(" ")
        serial += self.verbalize_field("serial", self.serial, leading_space=True)
        reference = self.verbalize_field("chapter_verse", self.chapter_verse)
        reference |= self.verbalize_field("score", self.score)
        reference |= self.verbalize_field("range", self.counter_range)
        reference |= self.verbalize_field("ordinal_reference", self.ordinal_reference)
        self.verbalizer = self.delete_tokens(self.sign_verbalizer.ques + (integer | counter) | serial | reference)
