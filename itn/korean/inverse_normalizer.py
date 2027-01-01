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

from pynini import union
from pynini.lib.pynutil import add_weight, delete

from itn.korean.rules.cardinal import Cardinal
from itn.korean.rules.date import Date
from itn.korean.rules.decimal import Decimal
from itn.korean.rules.fraction import Fraction
from itn.korean.rules.measure import Measure
from itn.korean.rules.money import Money
from itn.korean.rules.ordinal import Ordinal
from itn.korean.rules.telephone import Telephone
from itn.korean.rules.time import Time
from itn.korean.rules.utils import josa_graph
from itn.korean.rules.whitelist import Whitelist
from itn.korean.rules.word import Word
from tn.processor import Processor, RuleSpec


TOKEN_ORDERS = {
    "cardinal": ["negative", "integer"],
    "date": ["year", "month", "day"],
    "decimal": ["negative", "integer_part", "fractional_part", "quantity"],
    "fraction": ["negative", "integer_part", "numerator", "denominator", "suffix"],
    "measure": ["negative", "numerator", "denominator", "value", "units"],
    "money": ["currency", "value"],
    "ordinal": ["integer", "counter", "suffix"],
    "telephone": ["number_part"],
    "time": ["prefix", "hours", "minutes", "seconds", "suffix"],
    "whitelist": ["value"],
    "word": ["value"],
}


class InverseNormalizer(Processor):
    def __init__(self, cache_dir=None, overwrite_cache=False):
        super().__init__(name="ko_inverse_normalizer", ordertype="itn", token_orders=TOKEN_ORDERS)
        self.build_fst("ko_itn", cache_dir, overwrite_cache, {})

    def build_tagger_and_verbalizer(self):
        cardinal = Cardinal()
        ordinal = Ordinal(cardinal)
        decimal = Decimal(cardinal)
        fraction = Fraction(cardinal, decimal)
        money = Money(decimal)
        word = Word()
        word_rule = RuleSpec(word, 100)
        rules = (
            RuleSpec(cardinal, 1.1),
            RuleSpec(ordinal, 1.1),
            RuleSpec(decimal, 1.1),
            RuleSpec(fraction, 1.0),
            RuleSpec(Time(), 1.0),
            RuleSpec(Date(cardinal), 1.1),
            RuleSpec(money, 1.1),
            RuleSpec(Telephone(), 1.1),
            RuleSpec(Measure(cardinal), 1.1),
            RuleSpec(Whitelist(), 1.01),
            word_rule,
        )
        classify = self.tagger_union(rules)
        # Require a word boundary for durations so 중요한 시간 cannot become 중요 1시간.
        duration = add_weight(ordinal.duration_tagger, 1.1)
        # Attached to a finished token, 만 is the particle "only" (오 분만), not another 10000.
        # After a bare cardinal it stays a magnitude, so 이만 삼만 cannot become 이만 삼 and 만.
        finished = self.tagger_union([spec for spec in rules if spec.rule is not cardinal]) | duration
        particle = add_weight(word.add_tokens(word.tag_field("value", union("만", "만이"))), 1.0)
        with_particle = finished + particle
        group = (classify | duration | with_particle) + (classify | with_particle).star
        # Match 의 only at the end of a group so it cannot split 의자.
        group |= add_weight(ordinal.genitive_tagger, 1.1)
        # Keep written amounts from starting inside 1.5억 달러 or ending inside 100만 원주민.
        written_money = add_weight(money.written_tagger, 1.1)
        # Match particles to the final syllable in currency.tsv. Final ㄹ takes 로 like a vowel.
        consonants = union("원", "엔", "안")  # 원, 엔, 위안
        endings = (
            (consonants, ("이", "은", "을", "으로")),
            ("불", ("이", "은", "을", "로")),
            (self.VCHAR - union(consonants, "불"), ("가", "는", "를", "로")),
        )
        amounts = [((self.VSIGMA + final) @ written_money, josa_graph(forms) | "만이") for final, forms in endings]

        def with_ending(punctuation=None):
            def attach(amount, josa):
                ending = josa if punctuation is None else josa.ques + punctuation
                return amount + add_weight(word.add_tokens(word.tag_field("value", ending)), 1.0)

            return union(*(attach(amount, josa) for amount, josa in amounts))

        # A period before digits belongs to an unsupported decimal, as in 1억 원/.5억달러.
        after_period = ((self.VCHAR - self.DIGIT) + self.VSIGMA) @ group
        group |= with_ending(self.PUNCT.star + ".") + after_period
        group |= written_money | with_ending() | with_ending(self.PUNCT.plus)
        group = with_ending(self.PUNCT.star + (self.PUNCT - ".")).star + group
        # A spaced fraction must not take just the 이 from 십 분의 이야기.
        group |= add_weight(fraction.spaced_tagger, 1.0)
        # Prefer 조명 (lighting) as a whole word, leaving 조 명 and 일조명 as counts.
        lighting = "조명" + (josa_graph(("이", "은", "을")) | "만이").ques
        group |= add_weight(word.add_tokens(word.tag_field("value", lighting)), 1.0)
        # Keep 세 with written digits so 루이 16세 마리 does not become 루이 16 3마리.
        group |= add_weight(word.add_tokens(word.tag_field("value", self.DIGIT.plus + "세")), 1.0)
        separator = delete(self.SPACE.plus)
        rest = (separator + group).star
        # Prefer initial 만일 ("if") over 10001 only with a later conditional ending.
        manil = add_weight("만일" @ word.tagger, 1.0)
        ending = (self.NOT_SPACE.plus + "면" + self.PUNCT.star) @ word.tagger
        # Break ties at existing spaces so 오 분 후에 keeps 후에 together.
        middle = add_weight(separator + group, self.MIN_NEG_WEIGHT).star
        conditional = manil + middle + separator + add_weight(ending, word_rule.tagger_weight)
        self.tagger = self.DELETE_SPACE + (group | conditional) + rest + self.DELETE_SPACE
        self.tagger |= word.add_tokens(word.tag_field("value", self.SPACE.plus))
        verbalize = self.verbalizer_union(rules)
        self.verbalizer = verbalize + (self.INSERT_SPACE + verbalize).star
        self.verbalizer @= self.build_rule(self.DELETE_EXTRA_SPACE)
        self.verbalizer @= self.build_rule(delete(" "), r="[EOS]")
