# Copyright (c) 2024 Xingchen Song (sxc19@tsinghua.org.cn)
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

import pytest

from tn.english.rules.money import Money
from tn.english.test.utils import parse_test_case


class TestMoney:

    money = Money(deterministic=False)
    money_cases = parse_test_case("data/money.txt")

    @pytest.mark.parametrize("written, spoken", money_cases)
    def test_money(self, written, spoken):
        assert self.money.normalize(written) == spoken

    @pytest.mark.parametrize("written, spoken", [
        ("$18.50", "eighteen dollars fifty cents"),
        ("$18.05", "eighteen dollars five cents"),
        ("$7.25", "seven dollars twenty five cents"),
        ("$1.01", "one dollar one cent"),
        ("$0.05", "five cents"),
        ("$0.01", "one cent"),
        ("$0.5", "fifty cents"),
    ])
    def test_minor_units_do_not_fall_back_to_decimal_in_nbest(self, written, spoken):
        outputs = self.money.normalize(written, nbest=8)
        assert outputs[0] == spoken
        assert all("point" not in output for output in outputs)
