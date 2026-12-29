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

from pynini import string_file, union
from pynini.lib.pynutil import delete, insert

from itn.utils import get_abs_path
from tn.processor import Processor


class Money(Processor):
    def __init__(self, decimal):
        super().__init__(name="money", ordertype="itn")
        nonzero = self.DIGIT - "0"
        grouped = nonzero + self.DIGIT**(0, 2) + (delete(",") + self.DIGIT**3).plus
        integer = (nonzero + self.DIGIT.star) | grouped
        # Each lower group occupies four places, e.g. 1억 370만 = 1 0370 0000.
        padded = union(*(insert("0" * (4 - n)) + self.DIGIT**n for n in range(1, 5)))
        padded |= nonzero + delete(",") + self.DIGIT**3
        units = ("만", "억", "조", "경")
        written = "0" + delete(union(*units))
        rest = insert("0000")
        for unit in units:
            written |= integer + delete(unit) + rest
            rest = (insert("0000") | delete(" ").ques + padded + delete(unit)) + rest
        currency = string_file(get_abs_path("korean/data/currency.tsv"))
        suffix = delete(" ").ques + insert(" ") + self.tag_field("currency", currency)
        self.tagger = self.add_tokens(self.tag_field("value", decimal.just_decimal) + suffix)
        self.written_tagger = self.add_tokens(self.tag_field("value", written) + suffix)
        # The pipeline owns the currency-before-value field permutation.
        fields_out = self.verbalize_field("currency", currency) + delete(" ")
        fields_out += self.verbalize_field("value", decimal.just_decimal | written)
        self.verbalizer = self.delete_tokens(fields_out)
