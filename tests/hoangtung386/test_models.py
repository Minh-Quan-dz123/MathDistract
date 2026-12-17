import unittest

from math_distractors.models import Branch, Q

from . import fakes


def make_branch(**overrides):
    values = {
        "problem_type_id": fakes.PROBLEM_TYPE,
        "method_index": 0,
        "step_index": 1,
        "steps": ["2x + 3 = 11", "2x = 11 + 3", "2x = 14", "x = 7"],
        "correct_step": "2x = 11 - 3",
        "wrong_step": "2x = 11 + 3",
        "final_answer": "7",
        "error_id": "CHUYENVEKHONGDOIDAU",
        "similarity": 0.71,
    }
    values.update(overrides)
    return Branch(**values)


class BranchTests(unittest.TestCase):
    def test_to_dict_matches_contract(self):
        record = make_branch().to_dict()
        self.assertEqual(
            list(record),
            [
                "contract_version",
                "problem_type_id",
                "method_index",
                "step_index",
                "steps",
                "correct_step",
                "wrong_step",
                "final_answer",
                "error_id",
                "similarity",
            ],
        )
        self.assertEqual(record["contract_version"], 1)
        self.assertIsInstance(record["steps"], list)

    def test_similarity_is_optional(self):
        self.assertNotIn("similarity", make_branch(similarity=None).to_dict())

    def test_wrong_step_must_sit_at_step_index(self):
        with self.assertRaises(ValueError):
            make_branch(step_index=2)


class QTests(unittest.TestCase):
    def test_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            Q("", fakes.SOLUTION, fakes.ANSWER)
        with self.assertRaises(ValueError):
            Q(fakes.QUESTION, [], fakes.ANSWER)
        with self.assertRaises(ValueError):
            Q(fakes.QUESTION, fakes.SOLUTION, " ")

    def test_steps_skip_restatement(self):
        q = Q(fakes.QUESTION, fakes.SOLUTION, fakes.ANSWER)
        flags = [step.is_injectable() for step in q.steps(q.sample_method)]
        self.assertEqual(flags, [False, True, True, True])


if __name__ == "__main__":
    unittest.main()
