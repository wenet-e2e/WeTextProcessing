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

        # Clock hours run from 0 to 23, minutes from 0 to 59. Leading zeros
        # are accepted on both fields (07h05).
        hours_number = pynini.union(
            *[str(hour) for hour in range(24)],
            *["0{}".format(hour) for hour in range(10)],
        ).optimize()
        minutes_number = pynini.union(
            *[str(minute) for minute in range(1, 60)],
            *["0{}".format(minute) for minute in range(1, 10)],
        ).optimize()

        hour_sep = delete(pynini.union("h", "H", ":"))
        with_minutes_digit = hour_sep + insert(" ") + self.tag_field("minutes", minutes_number)
        without_minute_digit = delete(pynini.union("h", "H")) + delete(" ").ques
        zero_minutes_digit = hour_sep + delete("0") + delete("0").ques + delete(" ").ques

        tagger = (self.tag_field("hours", hours_number) + (with_minutes_digit | without_minute_digit | zero_minutes_digit))
        self.tagger = self.add_tokens(tagger)

        strip_leading_zero = (delete("0").ques + self.DIGIT | (self.DIGIT - "0") + self.DIGIT)
        raw_one_or_two_digit = pynini.closure(self.DIGIT, 1, 2)
        # Minutes are feminine (minutes), so 31/41/51 read "et une".
        feminine_ending = cardinal.graph @ (self.VSIGMA + pynini.cross("un", "une"))
        masculine_inputs = pynini.difference(
            pynini.project(cardinal.graph, "input"),
            pynini.project(feminine_ending, "input"),
        )
        feminine = pynini.union(feminine_ending, masculine_inputs @ cardinal.graph).optimize()

        # "midi" and "minuit" are masculine: "midi et demi", "minuit et demi".
        midi_minuit_word = strip_leading_zero @ (pynini.cross("0", "minuit") | pynini.cross("12", "midi"))
        heure_word = strip_leading_zero @ (
            pynini.cross("1", "une heure")
            | pynini.cross("21", "vingt et une heures")
            | ((raw_one_or_two_digit - "0" - "1" - "12" - "21") @ cardinal.graph) + insert(" heures"))
        minutes_word = strip_leading_zero @ (pynini.cross("15", "et quart")
                                             | pynini.cross("30", "et demie")
                                             | ((raw_one_or_two_digit - "15" - "30") @ feminine))
        minutes_word_midi_minuit = strip_leading_zero @ (pynini.cross("15", "et quart")
                                                         | pynini.cross("30", "et demi")
                                                         | ((raw_one_or_two_digit - "15" - "30") @ feminine))

        with_minutes = insert(" ") + self.verbalize_field("minutes", minutes_word, leading_space=True)
        with_minutes_midi_minuit = insert(" ") + self.verbalize_field("minutes", minutes_word_midi_minuit, leading_space=True)
        verbalizer = (self.verbalize_field("hours", midi_minuit_word) + with_minutes_midi_minuit.ques
                      | self.verbalize_field("hours", heure_word) + with_minutes.ques)
        self.verbalizer = self.delete_tokens(verbalizer)
