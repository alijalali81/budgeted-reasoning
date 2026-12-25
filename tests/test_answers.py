import unittest

from budgeted_reasoning.answers import (
    extract_answer,
    format_fraction,
    majority_vote,
    normalize_answer,
    plurality_trace,
    vote_counts,
)


class AnswerNormalizationTests(unittest.TestCase):
    def test_integer_currency_and_commas(self) -> None:
        self.assertEqual(normalize_answer("$1,234.50"), "1234.5")
        self.assertEqual(normalize_answer("54.00"), "54")
        self.assertEqual(normalize_answer("  +7  "), "7")

    def test_fraction_and_decimal_equivalence(self) -> None:
        self.assertEqual(normalize_answer("3/4"), "0.75")
        self.assertEqual(normalize_answer("0.75"), "0.75")
        self.assertEqual(normalize_answer("2469/2"), "1234.5")
        self.assertEqual(normalize_answer("1/3"), "1/3")

    def test_latex_fraction(self) -> None:
        self.assertEqual(normalize_answer(r"\frac{3}{4}"), "0.75")
        self.assertEqual(normalize_answer(r"$\frac{1}{2}$"), "0.5")

    def test_negative_numbers(self) -> None:
        self.assertEqual(normalize_answer("-12.50"), "-12.5")
        self.assertEqual(normalize_answer("\u22123"), "-3")

    def test_non_numeric_fallback(self) -> None:
        self.assertEqual(normalize_answer("  **Yes** "), "yes")
        self.assertIsNone(normalize_answer("   "))
        self.assertIsNone(normalize_answer(None))

    def test_format_fraction(self) -> None:
        self.assertEqual(format_fraction(__import__("fractions").Fraction(6, 4)), "1.5")
        self.assertEqual(format_fraction(__import__("fractions").Fraction(2, 3)), "2/3")


class AnswerExtractionTests(unittest.TestCase):
    def test_final_answer_marker(self) -> None:
        text = "Maya pays 46 and gets 54 change.\nThe final answer is <54>."
        self.assertEqual(extract_answer(text), "54")

    def test_boxed_takes_priority(self) -> None:
        text = "Earlier I thought the answer is 10. Later:\n\\boxed{\\frac{3}{4}}"
        self.assertEqual(extract_answer(text), "0.75")

    def test_nested_boxed_and_last_boxed(self) -> None:
        text = r"First \boxed{1/2}, corrected: \boxed{\frac{5}{2}}"
        self.assertEqual(extract_answer(text), "2.5")

    def test_answer_marker(self) -> None:
        self.assertEqual(extract_answer("Reasoning...\nAnswer: $1,234.50"), "1234.5")

    def test_last_number_fallback(self) -> None:
        self.assertEqual(extract_answer("First 3 plus 4 is 7, and 7*2=14"), "14")

    def test_empty_and_missing(self) -> None:
        self.assertIsNone(extract_answer(""))
        self.assertIsNone(extract_answer("No numeric value appears here."))

    def test_marker_with_text_units(self) -> None:
        text = "The final answer is 54 dollars."
        self.assertEqual(extract_answer(text), "54")

    def test_echoed_placeholder_is_not_an_answer(self) -> None:
        self.assertIsNone(extract_answer("So the answer is 54.\nThe final answer is <number>."))
        self.assertIsNone(extract_answer("The final answer is number."))
        self.assertEqual(
            extract_answer("The final answer is <number>.\nWait, correcting: answer: 12"),
            "12",
        )


class VotingTests(unittest.TestCase):
    def test_majority_vote(self) -> None:
        self.assertEqual(majority_vote(["1", "2", "1"]), "1")

    def test_tie_goes_to_earliest(self) -> None:
        self.assertEqual(majority_vote(["2", "1", "2", "1"]), "2")
        self.assertEqual(majority_vote(["5", "5", "7", "7"]), "5")

    def test_none_is_ignored(self) -> None:
        self.assertEqual(majority_vote([None, "4", None, "4", "5"]), "4")
        self.assertIsNone(majority_vote([None, None]))
        self.assertIsNone(majority_vote([]))

    def test_vote_counts_preserve_first_seen_order(self) -> None:
        counts = vote_counts(["7", None, "3", "7", "5"])
        self.assertEqual(list(counts.items()), [("7", 2), ("3", 1), ("5", 1)])

    def test_plurality_trace(self) -> None:
        self.assertEqual(plurality_trace(["2", "1", "1", "2", "2"]), ["2", "2", "1", "2", "2"])


if __name__ == "__main__":
    unittest.main()
