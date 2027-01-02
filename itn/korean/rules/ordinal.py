# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

from pynini import accep, cross, difference, string_file, union
from pynini.lib.pynutil import delete, insert

from itn.korean.rules.utils import josa_graph
from itn.utils import get_abs_path
from tn.processor import Processor


class Ordinal(Processor):
    def __init__(self, cardinal):
        super().__init__(name="ordinal", ordertype="itn")
        digit = string_file(get_abs_path("korean/data/ordinals/digit.tsv"))
        cardinal_digit = string_file(get_abs_path("korean/data/numbers/digit.tsv"))
        tens = cross("열", "10") | cross("열", "1") + digit
        twenties = cross("스무", "20") | cross("스물", "2") + digit
        thirties = cross("서른", "30") | cross("서른", "3") + digit
        two_to_nine = difference(self.input_projection(digit), "한") @ digit
        native = (cross("첫", "1") | two_to_nine | tens | twenties | thirties).optimize()
        below_40 = cardinal_digit
        for word in ("십", "이십", "삼십"):
            below_40 |= union(word) + self.input_projection(cardinal_digit).ques
        over_40 = difference(self.input_projection(cardinal.just_cardinals), self.input_projection(below_40))
        over_40 = (over_40 @ cardinal.just_cardinals).optimize()
        ordinal = (native | over_40) + self.DELETE_SPACE + union("번째")
        written = self.DIGIT.plus + union("만", "억", "조", "경")
        native_counting = (digit | tens | twenties | thirties).optimize()
        counting = (native_counting | over_40 | written).optimize()
        counter = string_file(get_abs_path("korean/data/ordinals/counter_suffix.tsv"))
        # Keep 대로 (e.g. 말한 대로) from being read as counter 대 plus a 로-initial suffix.
        suffix = josa_graph()
        suffix_no_ro = difference(suffix, union("로", "로부터", "로까지")).optimize()

        def counted_branch(counter_graph, suffix_graph, numbers=counting):
            branch = self.tag_field("integer", numbers) + self.DELETE_SPACE + insert(" ")
            branch += self.tag_field("counter", counter_graph)
            branch += (self.DELETE_SPACE + insert(" ") + self.tag_field("suffix", suffix_graph)).ques
            return branch

        counted = counted_branch(counter - accep("대"), suffix) | counted_branch(accep("대"), suffix_no_ro)
        # Require a space before the counter to avoid reading 세대의 or 조명의 as counts.
        genitive = self.tag_field("integer", counting) + cross(self.SPACE.plus, " ")
        genitive += self.tag_field("counter", counter) + insert(" ") + self.tag_field("suffix", accep("의"))
        self.genitive_tagger = self.add_tokens(genitive)
        # Leave Sino-Korean durations such as 백 시간 to the measure rule.
        self.duration_tagger = self.add_tokens(counted_branch(accep("시간"), suffix, native_counting))
        self.tagger = self.add_tokens(self.tag_field("integer", ordinal) | counted)
        counted_out = self.verbalize_field("integer", counting) + delete(" ")
        counted_out += self.verbalize_field("counter", counter | accep("시간"))
        counted_out += (delete(" ") + self.verbalize_field("suffix", suffix | "의")).ques
        self.verbalizer = self.delete_tokens(self.verbalize_field("integer", ordinal) | counted_out)
