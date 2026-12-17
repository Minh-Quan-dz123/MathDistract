import unittest

from math_distractors.call_api_and_prompt.prompts import (
    build_injection_prompt,
    build_injection_retry_prompt,
    build_methods_prompt,
)

from . import fakes

ERROR = {
    "error_id": "CHUYENVEKHONGDOIDAU",
    "name": "Chuyển vế không đổi dấu.",
    "examples": [
        {"problem_type_id": "OTHER", "incorrect_step": "khác 1"},
        {"problem_type_id": "OTHER", "incorrect_step": "khác 2"},
        {"problem_type_id": fakes.PROBLEM_TYPE, "incorrect_step": "cùng dạng"},
    ],
}


class PromptTests(unittest.TestCase):
    def test_methods_prompt_contains_input(self):
        system, user = build_methods_prompt(
            fakes.QUESTION, fakes.SOLUTION, fakes.ANSWER, 2
        )
        self.assertIn('"methods"', system)
        self.assertIn(fakes.QUESTION, user)
        self.assertIn("tối đa 2", user)

    def test_same_problem_type_examples_come_first(self):
        _, user = build_injection_prompt(
            fakes.QUESTION,
            fakes.SOLUTION,
            1,
            [ERROR],
            problem_type_id=fakes.PROBLEM_TYPE,
        )
        self.assertIn('["cùng dạng", "khác 1"]', user)
        self.assertNotIn("khác 2", user)
        self.assertIn('(chỉ số 1): "2x = 11 - 3"', user)

    def test_retry_prompt_mentions_previous_answer(self):
        _, user = build_injection_retry_prompt(
            fakes.QUESTION,
            fakes.SOLUTION,
            1,
            ERROR,
            {"final_answer": "4.0"},
            fakes.ANSWER,
        )
        self.assertIn('"final_answer": "4.0"', user)
        self.assertIn('đáp án đúng "4"', user)


if __name__ == "__main__":
    unittest.main()
