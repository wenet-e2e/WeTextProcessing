# Copyright (c) 2022 Xingchen Song (sxc19@tsinghua.org.cn)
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

from pynini import cross, string_file, union
from pynini.lib.pynutil import delete

from itn.chinese.rules.cardinal import Cardinal
from tn.processor import Processor
from itn.utils import get_abs_path


class Math(Processor):

    def __init__(self, cardinal=None):
        super().__init__(name="math")
        self.cardinal = cardinal or Cardinal()
        self.build_tagger()
        self.build_verbalizer()

    def build_tagger(self):
        operator = string_file(get_abs_path("chinese/data/math/operator.tsv"))

        number = self.cardinal.number
        # Keep range and ratio words (到, 比) numeric: 从A到B is not math.
        numeric_operator = operator | cross("乘以", "×")
        numeric = number + (numeric_operator + number).plus
        variable = self.ALPHA | cross("阿尔法", "a") | union(*"αβγδεζηθικλμνξοπρστυφχψω")
        arithmetic = union("加", "减", "除", "等于") @ operator
        multiply = union("乘", "乘以")
        multiply_sign = cross(multiply, "×")

        # A numeric coefficient is written next to the variable (四乘x -> 4x).
        # Keep an explicit multiplication sign after a variable (x乘y -> x×y).
        coefficient = number + delete(multiply) + variable
        factor = variable | number
        product = (variable | coefficient) + (multiply_sign + factor).plus
        # Numeric subexpressions are operands too, so mixed expressions convert
        # as a whole instead of splitting around a new variable subexpression.
        numeric_product = numeric + (multiply_sign + factor).plus
        term = numeric | numeric_product | variable | number | coefficient | product
        self.graph = (
            numeric | coefficient | product | numeric_product
            | term + (arithmetic + term).plus
        ).optimize()
        self.tagger = self.add_tokens(self.tag_field("value", self.graph))

    def build_verbalizer(self):
        self.verbalizer = self.delete_tokens(self.verbalize_field("value", self.graph))
