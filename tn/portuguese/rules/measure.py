# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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


TOKEN_ORDER = {}
FEMININE_UNITS = ("caloria", "hora", "milha", "quilocaloria", "rotação", "rotações", "tonelada")


class Measure(Processor):
    """Flat raw measures: a cardinal, decimal or fraction followed by a unit symbol.

    A cardinal 1 takes the singular unit; feminine units make the cardinal
    feminine (1 h -> uma hora, 200 t -> duzentas toneladas).
    """

    def __init__(self, cardinal, decimal, fraction):
        super().__init__("measure", token_orders=TOKEN_ORDER)
        singular = pynini.string_file(get_abs_path("portuguese/data/measure/measurements_singular.tsv"))
        plural = pynini.string_file(get_abs_path("portuguese/data/measure/measurements_plural.tsv"))
        feminine = (pynini.union(*FEMININE_UNITS) + self.VSIGMA).optimize()
        masculine = pynini.difference(self.VSIGMA, feminine)
        singular_fem = (singular @ feminine).optimize()
        plural_fem = (plural @ feminine).optimize()
        singular_masc = (singular @ masculine).optimize()
        plural_masc = (plural @ masculine).optimize()
        units = (singular | plural).optimize()

        sign_t = (self.tag_field("negative", cardinal.sign) + insert(" ")).ques
        sign_v = (self.verbalize_field("negative", cardinal.sign) + delete(" ")).ques
        number_t = (
            sign_t + self.tag_field("integer", cardinal.graph)
            | decimal.fields_tagger
            | fraction.fields_tagger
        )
        self.tagger = self.add_tokens(number_t + self.DELETE_SPACE + insert(" ") + self.tag_field("units", units))

        def unit(graph):
            return insert(" ") + self.verbalize_field("units", graph, leading_space=True)

        one = pynini.accep("1")
        other = pynini.difference(self.VSIGMA, "1")
        cardinal_v = (
            sign_v + self.verbalize_field("integer", one @ cardinal.graph_fem) + unit(singular_fem)
            | sign_v + self.verbalize_field("integer", other @ cardinal.graph_fem) + unit(plural_fem)
            | sign_v + self.verbalize_field("integer", one @ cardinal.graph) + unit(singular_masc)
            | sign_v + self.verbalize_field("integer", other @ cardinal.graph) + unit(plural_masc)
        )
        number_v = (decimal.fields_verbalizer | fraction.fields_verbalizer) + unit(plural)
        self.verbalizer = self.delete_tokens(cardinal_v | number_v)
