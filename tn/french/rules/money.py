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
from pynini.lib import pynutil
from pynini.lib.pynutil import delete, insert

from tn.processor import Processor
from tn.utils import get_abs_path, load_labels

# The verbalizer reads the amount before naming the currency.
TOKEN_ORDER = {"money": ["negative", "integer_part", "fractional_part", "quantity", "currency"]}
FEMININE = ("livre",)


class Money(Processor):
    """Amounts with a currency, e.g. ``3,50 €`` -> ``trois euros cinquante``.

    The tagger keeps the written amount fields and the currency symbol, which
    may come first (``€3``). One or two decimals are minor units; longer ones
    are read as a decimal number. Amounts below one unit name the minor unit
    (``0,50 €`` -> ``cinquante centimes``).
    """

    def __init__(self, cardinal, decimal):
        super().__init__("money", token_orders=TOKEN_ORDER)
        currencies = [(row + ["", ""])[:5] for row in load_labels(get_abs_path("french/data/money/currency.tsv"))]
        symbols = pynini.union(*[pynini.escape(row[0]) for row in currencies]).optimize()
        quantities = pynini.string_file(get_abs_path("french/data/numbers/quantities.tsv"))
        digit = self.DIGIT

        # Tagger: amount and currency in either order.
        sign = (self.tag_field("negative", cardinal.sign) + insert(" ")).ques
        amount = self.tag_field("integer_part", cardinal.graph)
        amount += (delete(",") + insert(" ") + self.tag_field("fractional_part", digit.plus)).ques
        amount += (delete(" ") + insert(" ") + self.tag_field("quantity", quantities)).ques
        currency = self.tag_field("currency", symbols)
        space = delete(" ").ques + insert(" ")
        # Keep both parts of "12€05" or "12 € 05" in one token.
        split_symbols = pynini.union(*[pynini.escape(row[0]) for row in currencies if row[3]])
        split = self.tag_field("integer_part", cardinal.graph) + space + self.tag_field("currency", split_symbols)
        split += space + self.tag_field("fractional_part", digit**2)
        currency_first = pynutil.add_weight(currency + space + amount, 0.01)
        self.tagger = self.add_tokens(sign + (amount + space + currency | currency_first | split))

        # Verbalizer: one branch per currency, which names both units.
        below_two = pynini.union("0", "1")
        above_one = self.VSIGMA - below_two
        two_digits = digit**2 | digit + insert("0")
        cents = two_digits @ (delete("0").ques + (digit - "0") + digit.ques) @ cardinal.graph
        no_cents = delete(" ") + self.verbalize_field("fractional_part", delete(pynini.union("0", "00")))
        integer = self.verbalize_field("integer_part", cardinal.graph)
        # Some digit groups (e.g. 1001) have no grouped decimal reading.
        single = digit @ cardinal.graph
        grouped = pynini.arcmap(self.input_projection(decimal.fractional), map_type="rmweight").optimize()
        fallback = (digit.plus - grouped) @ (single + (insert(" ") + single).star)
        fractional = (decimal.fractional | fallback).optimize()
        fraction = insert(" virgule ") + self.verbalize_field("fractional_part", fractional, leading_space=True)
        long_fraction = (digit**3 + digit.star) @ fractional
        quantity = insert(" ") + self.verbalize_field("quantity", quantities, leading_space=True)
        # Round millions are nouns: "un million d'euros", "deux millions de dollars".
        noun = self.VSIGMA + pynini.union("million", "milliard") + pynini.accep("s").ques

        branches = []
        for symbol, singular, plural, minor, minors in currencies:
            number = cardinal.feminine if singular in FEMININE else cardinal.graph
            of = insert((" d'" if plural.startswith("e") else " de ") + plural)
            large = above_one @ number
            major = (below_two @ number) + insert(" " + singular)
            major |= (large @ (self.VSIGMA - noun)) + insert(" " + plural) | (large @ noun) + of
            reading = self.verbalize_field("integer_part", major) + no_cents.ques
            reading |= integer + fraction.ques + quantity + of
            if minor:
                units = self.verbalize_field("integer_part", (self.VSIGMA - "0") @ major)
                reading |= units + self.verbalize_field("fractional_part", insert(" ") + cents, leading_space=True)
                minor_graph = pynini.cross("01", "un " + minor)
                minor_graph |= (two_digits @ (digit**2 - "00" - "01")) @ cents + insert(" " + minors)
                reading |= self.verbalize_field("integer_part", delete("0")) + self.verbalize_field(
                    "fractional_part", minor_graph, leading_space=True)
            decimals = long_fraction if minor else fractional
            for value, name in ((below_two, singular), (above_one, plural)):
                reading |= self.verbalize_field("integer_part", value @ number) + insert(
                    " virgule ") + self.verbalize_field("fractional_part", decimals, leading_space=True) + insert(" " + name)
            symbol_verb = self.verbalize_field("currency", delete(pynini.escape(symbol)), leading_space=True)
            branches.append(reading + symbol_verb)
        sign = (self.verbalize_field("negative", cardinal.sign) + pynini.accep(" ")).ques
        self.verbalizer = self.delete_tokens(sign + pynini.union(*branches).optimize())
