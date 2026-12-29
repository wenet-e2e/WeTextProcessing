# Copyright (c) 2023, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

import pynini
from pynini.lib.pynutil import delete, insert

from tn.processor import Processor
from tn.utils import get_abs_path


class Cardinal(Processor):
    """Cardinals below 10^12, e.g. ``9837`` -> ``تسعة اَلاف وثمان مئة وسبعة وثلاثون``.

    The tagger keeps the written digits (and an optional ``-``); the
    verbalizer spells them out. Every place value consumes exactly one digit.
    """

    def __init__(self):
        super().__init__("cardinal", token_orders={})
        self.build_graphs()
        self.build_tagger()
        self.build_verbalizer()

    def build_graphs(self):
        digit = pynini.string_file(get_abs_path("arabic/data/number/digit.tsv"))
        digit_100 = pynini.string_file(get_abs_path("arabic/data/number/digit_100.tsv"))
        digit_1000 = pynini.string_file(get_abs_path("arabic/data/number/digit_1000.tsv"))
        teens = pynini.string_file(get_abs_path("arabic/data/number/teens.tsv"))
        # tens.tsv also lists 10 -> مئة, which would let "100" pose as two digits.
        tens = self.DIGIT @ pynini.string_file(get_abs_path("arabic/data/number/tens.tsv"))
        flops = pynini.string_file(get_abs_path("arabic/data/number/flops.tsv"))
        conjunction = insert(" و")

        # 21..99 are read ones first: 34 -> أربعة وثلاثون.
        compound = flops @ (digit + conjunction + tens)
        two_digits = teens | tens + delete("0") | compound
        self.below_hundred = (digit | two_digits).optimize()

        def tail(width, lower):
            """Remainder after a leading place value of ``width`` digits."""
            # NeMo's small penalty on round hundreds/thousands.
            rest = delete("0" * width, weight=0.001)
            for zeros, graph in enumerate(lower):
                rest |= delete("0" * zeros) + conjunction + graph
            return rest

        hundred_tail = tail(2, [two_digits, digit])
        hundreds = pynini.union(
            pynini.cross("1", "مئة"),
            pynini.cross("2", "مئتان"),
            digit_100 + insert(" مئة"),
        ) + hundred_tail
        self.hundreds = hundreds.optimize()

        below_thousand = (self.below_hundred | self.hundreds).optimize()

        # The counted noun is plural after 3..10, also at the end of a larger
        # count: 103000 -> مئة وثلاثة اَلاف, but 100000 -> مئة ألف.
        nonzero = self.DIGIT - "0"
        plural = self.DIGIT.ques + ("0" + (self.DIGIT - "0" - "1" - "2") | "10")
        plural |= pynini.union(*"3456789")
        singular = pynini.difference(nonzero + self.DIGIT**(0, 2), pynini.union(plural, "1", "2", "200"))

        def scale(noun, few):
            """Counts 1..999 of a power of thousand."""
            return pynini.union(
                pynini.cross("1", noun),
                pynini.cross("2", noun + "ان"),
                pynini.cross("200", "مئتا " + noun),
                plural @ below_thousand + insert(" " + few),
                singular @ below_thousand + insert(" " + noun),
            ).optimize()

        padded = delete("0").star + nonzero + self.DIGIT.star
        graph = below_thousand
        rest = tail(3, [self.hundreds, two_digits, digit])
        for noun, few in (("ألف", "اَلاف"), ("مليون", "ملايين"), ("مليار", "مليارات")):
            count = scale(noun, few)
            graph |= count + rest
            rest = (delete("000") + rest | conjunction + (self.DIGIT**3 @ padded @ count) + rest).optimize()

        self.graph = graph.optimize()
        self.graph_with_leading_zeros = (delete("0").star + self.graph).optimize()
        self.sign = pynini.cross("-", "سالب ")

        # A final dual loses its nun before the counted noun:
        # 2000000 -> مليونان, but $2000000 -> مليونا دولار.
        dual = pynini.union("مئتا", "ألفا", "مليونا", "مليارا")
        construct = self.VSIGMA + dual + delete("ن")
        construct |= pynini.difference(self.VSIGMA, self.VSIGMA + dual + "ن")
        self.graph_before_noun = (self.graph_with_leading_zeros @ construct).optimize()

    def build_tagger(self):
        negative = self.tag_field("negative", self.sign) + insert(" ")
        integer = self.tag_field("integer", self.graph_with_leading_zeros)
        self.tagger = self.add_tokens(negative.ques + integer)

    def build_verbalizer(self):
        negative = self.verbalize_field("negative", self.sign) + delete(" ")
        integer = self.verbalize_field("integer", self.graph_with_leading_zeros)
        self.verbalizer = self.delete_tokens(negative.ques + integer)
