import unittest

from math_distractors.call_api_and_prompt.generate import DistractorGenerator
from math_distractors.models import Q

from . import fakes

WRONG = fakes.injection("CHUYENVEKHONGDOIDAU", "2x = 11 + 3", ["2x = 14", "x = 7"], "7")


class InjectionTests(unittest.TestCase):
    def setUp(self):
        self.q = Q(fakes.QUESTION, fakes.SOLUTION, fakes.ANSWER)
        self.q.problem_type_id = fakes.PROBLEM_TYPE

    def inject(self, responses, labeler=None, step_index=1):
        llm = fakes.FakeLLMClient(responses)
        labeler = labeler or fakes.FakeLabeler()
        generator = DistractorGenerator(llm, labeler, fakes.CATALOG)
        branches = generator.inject(self.q, self.q.sample_method, step_index)
        return branches, llm, labeler

    def test_builds_contract_branch(self):
        branches, llm, labeler = self.inject([{"injections": [WRONG]}])
        self.assertEqual(len(branches), 1)
        branch = branches[0]
        self.assertEqual(
            branch.steps, ("2x + 3 = 11", "2x = 11 + 3", "2x = 14", "x = 7")
        )
        self.assertEqual(branch.correct_step, "2x = 11 - 3")
        self.assertEqual(branch.wrong_step, "2x = 11 + 3")
        self.assertEqual(branch.final_answer, "7")
        self.assertEqual(branch.error_id, "CHUYENVEKHONGDOIDAU")
        self.assertEqual(branch.step_index, 1)
        self.assertEqual(branch.method_index, 0)
        self.assertEqual(
            labeler.error_calls[0],
            (
                "Lỗi CHUYENVEKHONGDOIDAU. 2x = 11 + 3",
                fakes.QUESTION,
                fakes.PROBLEM_TYPE,
            ),
        )
        user = llm.calls[0]["user"]
        self.assertIn("CHUYENVEKHONGDOIDAU", user)
        self.assertNotIn("LAMTRONSAIHANG", user)

    def test_drops_invalid_items(self):
        items = [
            fakes.injection("LAMTRONSAIHANG", "2x = 9", ["x = 4.5"], "4.5"),
            fakes.injection("SAIQUYTACDAU", "2x  =  11-3", ["2x = 8", "x = 4"], "4"),
            {"error_id": "SAIQUYTACDAU", "wrong_step": "2x = 1"},
            fakes.injection("SAIQUYTACDAU", "2x = -8", ["x = -4"], " "),
        ]
        branches, _, _ = self.inject([{"injections": items}])
        self.assertEqual(branches, [])

    def test_drops_label_mismatch(self):
        branches, _, _ = self.inject(
            [{"injections": [WRONG]}],
            labeler=fakes.FakeLabeler(override="SAIQUYTACDAU"),
        )
        self.assertEqual(branches, [])

    def test_last_step_may_have_no_following_steps(self):
        item = fakes.injection("SAIQUYTACDAU", "x = -4", [], "-4")
        branches, _, _ = self.inject([{"injections": [item]}], step_index=3)
        self.assertEqual(branches[0].steps[-1], "x = -4")
        self.assertEqual(branches[0].final_answer, "-4")

    def test_same_answer_retried_once_then_replaced(self):
        same = fakes.injection(
            "SAIQUYTACDAU", "2x = 11 - 3 + 0", ["2x = 8", "x = 4.0"], "4.0"
        )
        fixed = fakes.injection(
            "SAIQUYTACDAU", "2x = -11 - 3", ["2x = -14", "x = -7"], "-7"
        )
        branches, llm, _ = self.inject(
            [{"injections": [same]}, {"injections": [fixed]}]
        )
        self.assertEqual(len(llm.calls), 2)
        self.assertIn("4.0", llm.calls[1]["user"])
        self.assertEqual(branches[0].final_answer, "-7")

    def test_same_answer_kept_when_retry_still_same(self):
        same = fakes.injection(
            "SAIQUYTACDAU", "2x = 11 - 3 + 0", ["2x = 8", "x = 4"], "4.0"
        )
        branches, llm, _ = self.inject([{"injections": [same]}, {"injections": [same]}])
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(branches[0].final_answer, "4.0")

    def test_requires_problem_type(self):
        self.q.problem_type_id = None
        with self.assertRaises(ValueError):
            self.inject([])


class GenerateTests(unittest.TestCase):
    def test_full_flow_skips_restatement_and_deduplicates(self):
        q = Q(fakes.QUESTION, fakes.SOLUTION, fakes.ANSWER)
        llm = fakes.FakeLLMClient(
            [
                {"methods": []},
                {"injections": [WRONG, WRONG]},
                {"injections": []},
                {"injections": []},
            ]
        )
        generator = DistractorGenerator(llm, fakes.FakeLabeler(), fakes.CATALOG)
        branches = q.generate_branches(generator)
        self.assertEqual(q.problem_type_id, fakes.PROBLEM_TYPE)
        self.assertEqual(len(branches), 1)
        self.assertEqual(len(llm.calls), 4)
        for call, index in zip(llm.calls[1:], (1, 2, 3), strict=True):
            self.assertIn(f"(chỉ số {index})", call["user"])


if __name__ == "__main__":
    unittest.main()
