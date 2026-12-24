# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
# Copyright 2015 and onwards Google, Inc.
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

from pynini.lib.pynutil import add_weight, delete

from tn.processor import Processor


class Word(Processor):
    def __init__(self):
        super().__init__(name="word", ordertype="itn")
        # In 구조 대원 (rescue worker), 구조 does not mean nine trillion.
        # Prefer existing word boundaries in compounds such as 인명구조 대원.
        word = self.NOT_SPACE.plus | add_weight("구조 대원" + self.NOT_SPACE.star, 0.1)
        self.tagger = self.add_tokens(self.tag_field("value", word))
        graph = word | delete(self.SPACE.plus)
        self.verbalizer = self.delete_tokens(self.verbalize_field("value", graph))
