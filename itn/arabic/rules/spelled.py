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

from tn.processor import Processor


class Spelled(Processor):
    """Number words kept as they are, e.g. ``الثالث عشر`` and ``وثلاث مئة``.

    An ordinal, or a number with an attached particle (و، ف، ب، ك، ل، ال), is
    one token, so that its last word is not read as a number of its own.
    """

    def __init__(self, cardinal):
        super().__init__(name="spelled", ordertype="itn")
        prefix = pynini.union("ب", "ك", "ل", "ال", "بال", "كال", "لل")
        particle = pynini.union("و", "ف").ques + prefix | pynini.union("و", "ف")
        ordinal = pynini.union("حادي", "ثاني", "ثالث", "رابع", "خامس", "سادس", "سابع", "ثامن", "تاسع")
        # بضعة عشر is "ten-odd", not 10.
        ordinal = (ordinal | "بضع") + pynini.accep("ة").ques + " عشر" + pynini.accep("ة").ques
        number = pynini.intersect(self.input_projection(cardinal.graph), self.NOT_SPACE.plus + " " + self.VSIGMA)
        self.graph = (particle.ques + ordinal | particle + number).optimize()
        self.tagger = self.add_tokens(self.tag_field("value", self.graph))
        self.verbalizer = self.delete_tokens(self.verbalize_field("value", self.graph))
