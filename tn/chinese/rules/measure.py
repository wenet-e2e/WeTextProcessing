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

from pynini import accep, cross, difference, string_file, union
from pynini.lib.pynutil import add_weight, delete, insert

from tn.chinese.rules.cardinal import Cardinal
from tn.processor import Processor
from tn.utils import get_abs_path


class Measure(Processor):

    def __init__(self, cardinal=None):
        super().__init__(name="measure")
        self.cardinal = cardinal or Cardinal()
        self.measure = None
        self.denominator = None
        self.annual = None
        self.build_tagger()
        self.build_verbalizer()

    def build_tagger(self):
        units_en = string_file(get_abs_path("chinese/data/measure/units_en.tsv"))
        units_zh = string_file(get_abs_path("chinese/data/measure/units_zh.tsv"))
        units = add_weight((cross("k", "千") | cross("w", "万")), 0.1).ques + (units_en | units_zh)
        rmspace = delete(" ").ques
        to = cross("-", "到") | cross("~", "到") | accep("到")

        number = self.cardinal.number
        strip_comma = self.build_rule(delete(",") | delete("，"), self.DIGIT, self.DIGIT)
        number = strip_comma @ number
        # 第2名, 第2次: an ordinal keeps 二
        ordinal = accep("第") + rmspace + number + rmspace + units
        # 第2-3名, 第2-3章, 第2名-第3名: both ends are ordinals. Longer numbers are more
        # likely years (第2024-2025赛季) and are left to the other rules.
        rank = accep("第") + rmspace + (self.DIGIT**(1, 3) @ number) + rmspace
        ordinal |= rank + units.ques + rmspace + to + rmspace + accep("第").ques + rmspace + (self.DIGIT**(1, 3) @ number) + (
            rmspace + units).ques
        number_prefix = union("[BOS]", "[BOS]约", "[BOS]人均", "[BOS]约人均")
        number @= self.build_rule(cross("二", "两"), number_prefix, "[EOS]")
        # 1-11个，1个-11个
        prefix = number + (rmspace + units).ques + to
        measure = prefix.ques + number + rmspace + units | ordinal

        # 2月, 2号, 2日 (dates), 2两, 2次方 keep 二
        range_prefix = union("到", "到约", "到人均", "到约人均")
        for unit in ["两", "月", "号", "日", "次方"]:
            measure @= self.build_rule(cross("两" + unit, "二" + unit), l=number_prefix)
            measure @= self.build_rule(cross("两" + unit, "二" + unit), l=range_prefix, r="[EOS]")

        digits = self.cardinal.digits
        # 02月, 05日, 05-08日: the zero of a padded month or day is silent
        nonzero = difference(self.DIGIT, "0")
        padded = nonzero + (union("-", "~", "到") + self.DIGIT**(1, 2)).ques + accep(" ").ques + union("月", "日")
        before = union("[BOS]", "约", union(self.DIGIT, "月", "日") + union("-", "~", "到"))
        measure = self.build_rule(delete("0"), before, padded) @ measure
        # 02月05号, 02月05-08号: 05号 on its own may be a room or a player and keeps 零
        month = string_file(get_abs_path("chinese/data/date/m.tsv")) | string_file(get_abs_path("chinese/data/date/mm.tsv"))
        day = delete("0") + digits | self.DIGIT**(1, 2) @ self.cardinal.number
        day += (rmspace + accep("号").ques + to + rmspace + day).ques + rmspace + accep("号")
        month_day = month + rmspace + delete("月") + accep(" ").ques + day
        zero_day = self.VSIGMA + union("月", "月 ", "-", "~", "到") + accep("0") + self.VSIGMA
        measure |= zero_day @ (accep("约").ques + month_day + (to + month_day).ques)

        # xxxx年, xxxx-xxxx年
        yyyy = digits**4
        unit = accep("年") | accep("年度") | accep("赛季")
        # 2008 年: after a space, 1000 and 3000 to 9999 stay cardinal (9000 年的租约)
        year = yyyy | yyyy @ difference(union("一", "二") + self.VCHAR**3, "一零零零") + delete(" ")
        prefix = yyyy + (rmspace + unit).ques + rmspace + to + rmspace
        annual = prefix.ques + year + unit

        self.measure = measure.optimize()
        self.annual = annual.optimize()
        self.denominator = (measure | units).optimize()
        tagger = self.tag_field("value", self.measure | self.annual)

        # 10km/h
        rmsign = rmspace + delete("/") + rmspace
        tagger |= self.tag_field("numerator", self.measure) + rmsign + insert(" ") + self.tag_field(
            "denominator", self.denominator)
        self.tagger = self.add_tokens(tagger)

    def build_verbalizer(self):
        value = delete('value: "') + (self.measure | self.annual) + delete('"')
        self.verbalizer = self.delete_tokens(value)
        denominator = delete('denominator: "') + self.denominator + delete('" ')
        numerator = delete('numerator: "') + self.measure + delete('"')
        verbalizer = insert("每") + denominator + numerator
        self.verbalizer |= self.delete_tokens(verbalizer)
