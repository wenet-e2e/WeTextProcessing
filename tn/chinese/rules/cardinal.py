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

from pynini import accep, closure, cross, string_file
from pynini.lib.pynutil import add_weight, delete, insert

from tn.processor import Processor
from tn.utils import get_abs_path


class Cardinal(Processor):

    def __init__(self):
        super().__init__("cardinal")
        self.number = None
        self.digits = None
        self.cardinal = None
        self.build_tagger()
        self.build_verbalizer()

    def build_tagger(self):
        zero = string_file(get_abs_path("chinese/data/number/zero.tsv"))
        digit = string_file(get_abs_path("chinese/data/number/digit.tsv"))
        teen = string_file(get_abs_path("chinese/data/number/teen.tsv"))
        sign = string_file(get_abs_path("chinese/data/number/sign.tsv"))
        dot = string_file(get_abs_path("chinese/data/number/dot.tsv"))

        rmzero = delete("0") | delete("０")
        digits = zero | digit
        self.digits = digits

        # 11 => 十一, 10 => 十
        ten = teen + insert("十") + (digit | rmzero)
        # 21 => 二十一, 30 => 三十
        tens = digit + insert("十") + (digit | rmzero)
        # 111 => 一百一十一, 101 => 一百零一, 100 => 一百
        hundred = digit + insert("百") + (tens | (zero + digit) | rmzero**2)
        # 1111 => 一千一百一十一, 1001 => 一千零一, 1000 => 一千
        thousand = digit + insert("千") + (hundred | (zero + tens) | (rmzero + zero + digit) | rmzero**3)

        # exactly 4 input digits, not all zero
        four_nonzero = thousand | (zero + hundred) | (rmzero + zero + tens) | (rmzero**2 + zero + digit)
        # exactly 4 input digits, may be all zero
        four_any = four_nonzero | rmzero**4

        # 万级: 1,0000 ~ 9999,9999 (5~8位)
        ten_thousand = ((thousand | hundred | ten | digit) + insert("万") + four_any)

        # 亿级: 1,0000,0000 ~ 9999,9999,9999 (9~13位)
        hundred_million = ((thousand | hundred | ten | digit) + insert("亿") + (four_nonzero + insert("万") + four_any
                                                                               | rmzero**4 + ((zero + hundred)
                                                                                              | (rmzero + zero + tens)
                                                                                              | (rmzero**2 + zero + digit)
                                                                                              | (insert("零") + thousand))
                                                                               | rmzero**8))

        integer = digits | ten | tens
        number = digits | ten | hundred | thousand | ten_thousand | hundred_million
        # 15,000 => 一万五千, 1,000,000 => 一百万. It costs more than a comma between
        # two numbers (100), so that 1,2345 doesn't become 1,234 followed by 5.
        grouped = closure(self.DIGIT, 1, 3) + (accep(",") + self.DIGIT**3).plus
        number |= add_weight(grouped @ self.build_rule(delete(","), self.DIGIT, self.DIGIT) @ number, 120)
        number = number + (dot + digits.plus).ques
        number @= self.build_rule(cross("二百", "两百") | cross("二千", "两千") | cross("二万", "两万") | cross("二亿", "两亿"),
                                  "[BOS]").optimize()
        # -3% => 负百分之三, -2000 => 负两千
        unsigned_percent = insert("百分之") + number + delete("%")
        percent = sign.ques + unsigned_percent
        # 50%-60% => 百分之五十到百分之六十, 3-5% => 百分之三到百分之五. After "-" the
        # second number has no sign of its own, after "~" and "到" it may (-5%~-3%).
        space = delete(" ").ques
        percent_range = accep("约").ques + accep("人均").ques + sign.ques + insert("百分之") + number + delete("%").ques + space
        percent_range += (cross("-", "到") + space + unsigned_percent | (cross("~", "到") | accep("到")) + space + percent)
        # GPT-5.5 => GPT五点五, COVID-19 => COVID十九: after a word the hyphen joins, it is
        # not a minus sign. One letter (x-5) is left alone. It costs just under two characters
        # (200) plus a cardinal (1.06), so a number with a unit keeps its sign (ROE-3%, EPS-0.5元)
        # and a number is never split (AB-12个).
        hyphenated = add_weight(self.ALPHA**2 + delete("-") + number, 199.5)
        number = sign.ques + number
        self.number = accep("约").ques + accep("人均").ques + (number | percent)

        # cardinal string like 127.0.0.1, used in ID, IP, etc.
        cardinal = digits.plus + (dot + digits.plus)**3
        cardinal |= percent | percent_range | hyphenated
        # versions and section numbers: 2.0.1 => 二点零点一, 10.15.7 => 十点十五点七
        part = self.DIGIT**(1, 2) @ (integer | (zero + digits))
        cardinal |= part + (dot + part)**2
        # xxxx-xxx-xxx
        cardinal |= digits.plus + (delete("-") + digits.plus)**2
        # xxx-xxxxxxxx
        cardinal |= digits**3 + delete("-") + digits**8
        # well-known 5-digit service numbers (12306, etc.) and 11-digit mobile
        phone_digits = digits @ self.build_rule(cross("一", "幺"))
        known_phones = string_file(get_abs_path("chinese/data/cardinal/phone.tsv"))
        phone = self.DIGIT**5 @ known_phones
        phone |= phone_digits**11
        phone |= accep("尾号") + (accep("是") | accep("为")).ques + phone_digits**4
        cardinal |= add_weight(phone, -1.0)
        # 110, 120, etc. are also ordinary quantities (120题, 110公尺), so read them
        # as phone numbers only next to a word that says so (拨打120, 120急救)
        emergency = self.DIGIT**3 @ known_phones
        rmspace = delete(" ").ques
        before = string_file(get_abs_path("chinese/data/cardinal/phone_before.tsv"))
        after = string_file(get_abs_path("chinese/data/cardinal/phone_after.tsv"))
        cardinal |= before + rmspace + emergency | emergency + rmspace + after

        self.cardinal = cardinal.optimize()
        self.tagger = self.add_tokens(self.tag_field("value", self.cardinal))

    def build_verbalizer(self):
        verbalizer = delete('value: "') + self.cardinal + delete('"')
        self.verbalizer = self.delete_tokens(verbalizer)
