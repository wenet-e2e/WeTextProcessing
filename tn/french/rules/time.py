# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
# Copyright (c) 2024, WENET COMMUNITY.  Xingchen Song (sxc19@tsinghua.org.cn).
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

class Time(Processor):
    """
    Handle 15h30, 15:30, 15h
    """
    def __init__(self, cardinal):
        super().__init__("time", token_orders={})

        one_digit_number = self.DIGIT
        two_digit_number = self.DIGIT + self.DIGIT
        one_or_two_digit_number = one_digit_number | two_digit_number

        hour_sep = delete(pynini.union("h", "H", ":"))
        non_zero_minutes = one_digit_number | two_digit_number - "0" - "00"

        with_minutes_digit = hour_sep + insert(" ") + self.tag_field("minutes", non_zero_minutes)
        without_minute_digit = delete(pynini.union("h", "H")) + delete(" ").ques
        zero_minutes_digit = hour_sep + delete("0") + delete("0").ques + delete(" ").ques

        tagger = (
                self.tag_field("hours", one_or_two_digit_number)
                + (with_minutes_digit | without_minute_digit | zero_minutes_digit)
        )
        self.tagger = self.add_tokens(tagger)

        strip_leading_zero = (
                delete("0").ques + self.DIGIT
                | (self.DIGIT - "0") + self.DIGIT
        )

        raw_one_or_two_digit = pynini.closure(self.DIGIT, 1, 2)
        hours_word = strip_leading_zero @ (
                pynini.cross("0", "minuit")
                | pynini.cross("1", "une heure")
                | pynini.cross("12", "midi")
                | pynini.cross("21", "vingt et une heures")
                | ((raw_one_or_two_digit - "0" - "1" - "12" - "21") @ cardinal.graph) + insert(" heures")
        )
        minutes_word = strip_leading_zero @ (
                pynini.cross("1", "une")
                | pynini.cross("15", "et quart")
                | pynini.cross("30", "et demi")
                | pynini.cross("21", "vingt et une")
                | ((raw_one_or_two_digit - "0" - "1" - "15" - "30" - "21") @ cardinal.graph)
        )
        hours_verb = self.verbalize_field("hours", hours_word)
        with_minutes = insert(" ") + self.verbalize_field("minutes", minutes_word, leading_space=True)
        verbalizer = hours_verb + with_minutes.ques
        self.verbalizer = self.delete_tokens(verbalizer)