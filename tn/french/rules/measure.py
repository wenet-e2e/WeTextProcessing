# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from tn.french.rules.utils import load_pairs, ranked_map
from tn.processor import Processor

FEMININE_UNITS = ("calorie", "heure", "livre", "minute", "seconde")


def pluralize(name, suppletive):
    """Pluralizes French units, including compound and metric unit names."""

    if name in suppletive:
        return suppletive[name]
    if name == "pour cent":
        return name
    head, space, tail = name.partition(" ")
    if space:
        adjective = tail + "s" if tail in ("carré", "cube") else tail
        return pluralize(head, suppletive) + space + adjective
    for singular in sorted(suppletive, key=len, reverse=True):
        if name.endswith(singular):
            return name[:-len(singular)] + suppletive[singular]
    return name if name.endswith(("s", "x", "z")) else name + "s"


class Measure(Processor):
    """Quantities with units, e.g. ``5 km/s`` -> ``cinq kilomètres par seconde``.

    The tagger keeps the written number fields and the unit symbol (with an
    optional ``/unit`` denominator); the verbalizer reads the number and
    names the unit, singular below two and plural otherwise.
    """

    def __init__(self, cardinal, decimal):
        super().__init__("measure", token_orders={})
        units = load_pairs("french/data/measure/measurements.tsv")
        suppletive = dict(load_pairs("french/data/measure/suppletive.tsv"))
        singular = ranked_map(units)
        plural = ranked_map([(key, pluralize(name, suppletive)) for key, name in units])
        denominator = pynini.cross("/", " par ") + singular
        self.singular_units = (singular + denominator.ques).optimize()
        self.plural_units = (plural + denominator.ques).optimize()
        units_graph = self.singular_units | self.plural_units

        sign = cardinal.sign
        sign_tag = (self.tag_field("negative", sign) + insert(" ")).ques
        sign_verb = (self.verbalize_field("negative", sign) + delete(" ") + insert(" ")).ques
        integer_tag = self.tag_field("integer", cardinal.graph)
        decimal_tag = self.tag_field("integer_part", decimal.integer) + delete(",") + insert(" ")
        decimal_tag += self.tag_field("fractional_part", decimal.fractional)
        units_tag = delete(" ").ques + insert(" ") + self.tag_field("units", units_graph)
        self.tagger = self.add_tokens(sign_tag + (integer_tag | decimal_tag) + units_tag)

        # French units stay singular for magnitudes below two, including decimals.
        small = pynini.union("0", "1")
        large = self.VSIGMA - small
        feminine = self.VSIGMA + pynini.union(*FEMININE_UNITS) + pynini.accep("s").ques
        masculine = self.VSIGMA - feminine

        def fractional(integer):
            graph = self.verbalize_field("integer_part", integer @ decimal.integer) + insert(" virgule ")
            return graph + self.verbalize_field("fractional_part", decimal.fractional, leading_space=True)

        def units_verb(graph):
            return insert(" ") + self.verbalize_field("units", graph, leading_space=True)

        verbalizer = fractional(small) + units_verb(self.singular_units)
        verbalizer |= fractional(large) + units_verb(self.plural_units)
        # "1 km" -> "un kilomètre", "1 h" -> "une heure", "21 min" -> "vingt et une minutes".
        for gender, number in ((masculine, cardinal.graph), (feminine, cardinal.feminine)):
            one = self.verbalize_field("integer", small @ number)
            many = self.verbalize_field("integer", large @ number)
            verbalizer |= one + units_verb((singular @ gender) + denominator.ques)
            verbalizer |= many + units_verb((plural @ gender) + denominator.ques)
        self.verbalizer = self.delete_tokens(sign_verb + verbalizer)
