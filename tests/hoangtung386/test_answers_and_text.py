import unittest
from fractions import Fraction

from math_distractors.answers import answers_equal, normalize_answer
from math_distractors.text import (
    is_restatement,
    is_subsequence,
    normalize_step,
)

from . import fakes


class AnswerTests(unittest.TestCase):
    def test_equivalent_numbers(self):
        for other in ("45.0", "45,0", "45.00", " 45 "):
            self.assertTrue(answers_equal("45", other), other)
        self.assertTrue(answers_equal("1/2", "0.5"))
        self.assertTrue(answers_equal("−3/2", "-1.5"))

    def test_different_numbers_and_text(self):
        self.assertFalse(answers_equal("7", "4"))
        self.assertTrue(answers_equal("Vô  nghiệm", "vô nghiệm"))
        self.assertFalse(answers_equal("vô nghiệm", "4"))

    def test_empty_never_equal(self):
        self.assertIsNone(normalize_answer("  "))
        self.assertFalse(answers_equal("", ""))

    def test_comma_kept_when_dot_present(self):
        self.assertEqual(normalize_answer("45,5"), Fraction(91, 2))
        self.assertEqual(normalize_answer("1,000.5"), "1,000.5")


class TextTests(unittest.TestCase):
    def test_normalize_step(self):
        self.assertEqual(normalize_step("2,5 × 3 − 1"), "2.5*3-1")
        self.assertEqual(normalize_step("6 : 2"), "6/2")

    def test_subsequence(self):
        self.assertTrue(is_subsequence(["a", "c"], ["a", "b", "c"]))
        self.assertFalse(is_subsequence(["c", "a"], ["a", "b", "c"]))

    def test_restatement(self):
        self.assertTrue(is_restatement("2x + 3 = 11", fakes.QUESTION))
        self.assertFalse(is_restatement("2x = 8", fakes.QUESTION))
        self.assertFalse(is_restatement("3", fakes.QUESTION))


if __name__ == "__main__":
    unittest.main()
