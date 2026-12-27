# Copyright (c) 2022 Zhendong Peng (pzd17@tsinghua.org.cn)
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

from pynini import accep, cross, string_file, union
from pynini.lib.pynutil import delete, insert

from tn.chinese.rules.cardinal import Cardinal
from tn.processor import Processor
from tn.utils import get_abs_path


class Money(Processor):

    def __init__(self, cardinal=None):
        super().__init__(name="money")
        self.cardinal = cardinal or Cardinal()
        self.currency = None
        self.build_tagger()
        self.build_verbalizer()

    def build_tagger(self):
        code = string_file(get_abs_path("chinese/data/money/code.tsv"))
        symbol = string_file(get_abs_path("chinese/data/money/symbol.tsv"))

        number = self.cardinal.number
        self.currency = (code | symbol).optimize()
        symbols = self.input_projection(self.currency)

        # 3万, 1.5万亿, 1亿2千万, 3万5, 5万多, 100多
        two = self.build_rule(cross("二", "两"), "[BOS]", "[EOS]")
        plain = union(self.DIGIT, ".", ",").plus @ number @ two
        scale = union("百", "千", "万", "百万", "千万", "亿", "万亿")
        rest = (plain + scale).star + self.cardinal.digits.ques + accep("多").ques
        amount = number @ two + scale + rest | number + accep("多")
        # 5-10万, 5万-10万, 100-200, ¥100-¥200
        to = cross("-", "到") | cross("~", "到") | accep("到")
        amount |= number @ two + scale.ques + to + delete(symbols).ques + plain + (scale + rest).ques
        self.value = (number | amount).optimize()
        # 二美元 for $2, but 两元 for ￥2元 like 2元
        self.written_value = (self.value @ two).optimize()
        value = self.tag_field("value", self.value)
        tagger = self.tag_field("currency", self.currency) + delete(" ").ques + insert(" ") + value
        # ￥100元, $3万美元: the currency is written out as well, so the symbol is not read
        self.currency_name = (self.currency.copy().project("output") | union("欧元", "块")).optimize()
        rmspace = delete(" ").ques
        tagger |= delete(symbols) + rmspace + value + rmspace + insert(" ") + self.tag_field("currency", self.currency_name)
        self.tagger = self.add_tokens(tagger)

    def build_verbalizer(self):
        value = delete('value: "') + self.value + delete('" ')
        written_value = delete('value: "') + self.written_value + delete('" ')
        currency = delete('currency: "') + self.currency + delete('"')
        currency_name = delete('currency: "') + self.currency_name + delete('"')
        verbalizer = value + currency | written_value + currency_name
        self.verbalizer = self.delete_tokens(verbalizer)
