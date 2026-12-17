import io
import json
import tempfile
import unittest
from pathlib import Path

from math_distractors.__main__ import build_result, main
from math_distractors.models import DEFAULT_DATASET_ID
from math_distractors.scoring import ProbabilityScorer, StatsUnavailableError
from math_distractors.validation import (
    REASON_CORRECT_ANSWER,
    REASON_INAPPLICABLE_ERROR,
)

from . import fakes

REPO_ROOT = Path(__file__).resolve().parents[2]


def payload(**overrides):
    data = {
        "question": fakes.QUESTION,
        "solution": list(fakes.SOLUTION),
        "answer": fakes.ANSWER,
    }
    data.update(overrides)
    return data


class BuildResultTests(unittest.TestCase):
    def test_ranks_valid_branches_and_rejects_correct_answer(self):
        branches = [
            fakes.make_branch("7", error_id=fakes.ERROR_ID),
            fakes.make_branch("4", error_id=fakes.OTHER_ERROR_ID),
            fakes.make_branch("8", error_id=fakes.OTHER_ERROR_ID),
        ]
        generator = fakes.FakeGenerator(branches)
        scorer = fakes.FakeScorer(
            {
                fakes.ERROR_ID: (0.2, 0.3),
                fakes.OTHER_ERROR_ID: (0.6, 0.1),
            }
        )
        result = build_result(payload(), generator=generator, scorer=scorer)

        self.assertEqual(result["contract_version"], 1)
        self.assertEqual(result["data_source"], "simulated")
        self.assertEqual(result["problem_type_id"], fakes.PROBLEM_TYPE)
        self.assertEqual(result["dataset_id"], DEFAULT_DATASET_ID)
        self.assertEqual(
            result["input"],
            {
                "question": fakes.QUESTION,
                "solution": list(fakes.SOLUTION),
                "answer": fakes.ANSWER,
                "dataset_id": DEFAULT_DATASET_ID,
            },
        )
        self.assertEqual([item["rank"] for item in result["ranked"]], [1, 2])
        self.assertEqual(
            [item["final_answer"] for item in result["ranked"]], ["8", "7"]
        )
        self.assertEqual(result["ranked"][0]["error_id"], fakes.OTHER_ERROR_ID)
        self.assertEqual(result["ranked"][0]["score1"], 0.6)
        self.assertEqual(result["ranked"][0]["score2"], 0.1)
        self.assertEqual(result["ranked"][0]["correct_step"], "2x = 11 - 3")
        self.assertEqual(result["ranked"][0]["wrong_step"], "2x = 11 + 3")
        self.assertEqual(result["ranked"][0]["steps"], list(fakes.DEFAULT_STEPS))
        self.assertEqual(result["ranked"][0]["method_index"], 0)
        self.assertEqual(result["ranked"][0]["step_index"], 1)
        self.assertEqual(
            result["rejected"],
            [
                {
                    "final_answer": "4",
                    "error_id": fakes.OTHER_ERROR_ID,
                    "reason": REASON_CORRECT_ANSWER,
                }
            ],
        )
        self.assertEqual(scorer.calls, [(fakes.PROBLEM_TYPE, DEFAULT_DATASET_ID)])

    def test_ties_keep_input_order(self):
        branches = [
            fakes.make_branch("7", error_id=fakes.ERROR_ID),
            fakes.make_branch("9", error_id=fakes.OTHER_ERROR_ID),
        ]
        generator = fakes.FakeGenerator(branches)
        scorer = fakes.FakeScorer(
            {
                fakes.ERROR_ID: (0.5, 0.2),
                fakes.OTHER_ERROR_ID: (0.5, 0.2),
            }
        )
        result = build_result(payload(), generator=generator, scorer=scorer)
        self.assertEqual(
            [item["final_answer"] for item in result["ranked"]], ["7", "9"]
        )

    def test_branch_with_wrong_problem_type_is_rejected(self):
        branches = [
            fakes.make_branch("7", problem_type_id=fakes.PROBLEM_TYPE),
            fakes.make_branch(
                "9",
                error_id=fakes.OTHER_ERROR_ID,
                problem_type_id="DANGKHAC",
            ),
        ]
        result = build_result(
            payload(),
            generator=fakes.FakeGenerator(branches),
            scorer=fakes.FakeScorer(),
        )
        self.assertEqual(len(result["ranked"]), 1)
        self.assertEqual(result["rejected"][0]["reason"], REASON_INAPPLICABLE_ERROR)

    def test_empty_branches_use_generator_label(self):
        generator = fakes.FakeGenerator([])
        scorer = fakes.FakeScorer()
        result = build_result(payload(), generator=generator, scorer=scorer)
        self.assertEqual(result["problem_type_id"], fakes.PROBLEM_TYPE)
        self.assertEqual(generator.label_calls, [fakes.QUESTION])
        self.assertEqual(result["ranked"], [])
        self.assertEqual(result["rejected"], [])

    def test_real_probability_scorer(self):
        branches = [fakes.make_branch("7", error_id=fakes.ERROR_ID)]
        result = build_result(
            payload(),
            generator=fakes.FakeGenerator(branches),
            scorer=ProbabilityScorer(root=REPO_ROOT),
            root=REPO_ROOT,
        )
        self.assertEqual(len(result["ranked"]), 1)
        ranked = result["ranked"][0]
        self.assertGreaterEqual(ranked["score1"], 0)
        self.assertGreaterEqual(ranked["score2"], 0)
        self.assertIsInstance(ranked["score1"], float)
        self.assertIsInstance(ranked["score2"], float)


class MainTests(unittest.TestCase):
    def make_generator_and_scorer(self):
        branches = [
            fakes.make_branch("7", error_id=fakes.ERROR_ID),
            fakes.make_branch("4", error_id=fakes.OTHER_ERROR_ID),
        ]
        generator = fakes.FakeGenerator(branches)
        scorer = fakes.FakeScorer({fakes.ERROR_ID: (0.4, 0.1)})
        return generator, scorer

    def test_reads_file_and_prints_utf8_json(self):
        generator, scorer = self.make_generator_and_scorer()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "cau.json"
            path.write_text(json.dumps(payload(), ensure_ascii=False), encoding="utf-8")
            stdout = io.StringIO()
            stderr = io.StringIO()
            code = main(
                ["--input", str(path)],
                generator=generator,
                scorer=scorer,
                stdout=stdout,
                stderr=stderr,
            )
        self.assertEqual(code, 0)
        self.assertEqual(stderr.getvalue(), "")
        text = stdout.getvalue()
        self.assertIn("Giải phương trình", text)
        self.assertNotIn("\\u", text)
        output = json.loads(text)
        self.assertEqual(output["data_source"], "simulated")
        self.assertEqual(output["ranked"][0]["final_answer"], "7")
        self.assertEqual(output["rejected"][0]["reason"], REASON_CORRECT_ANSWER)

    def test_reads_stdin_by_default(self):
        generator, scorer = self.make_generator_and_scorer()
        stdout = io.StringIO()
        stderr = io.StringIO()
        code = main(
            [],
            generator=generator,
            scorer=scorer,
            stdin=io.StringIO(json.dumps(payload(), ensure_ascii=False)),
            stdout=stdout,
            stderr=stderr,
        )
        self.assertEqual(code, 0)
        self.assertEqual(
            json.loads(stdout.getvalue())["problem_type_id"], fakes.PROBLEM_TYPE
        )

    def test_bad_inputs_return_code_2(self):
        generator, scorer = self.make_generator_and_scorer()
        cases = [
            ("file missing", None, "/khong/co/tep.json"),
            ("bad json", "{khong phai json", None),
            ("missing answer", json.dumps({"question": "Q", "solution": ["a"]}), None),
            ("not an object", json.dumps([1, 2]), None),
        ]
        for label, stdin_text, input_path in cases:
            with self.subTest(label):
                stdout = io.StringIO()
                stderr = io.StringIO()
                argv = ["--input", input_path] if input_path else []
                code = main(
                    argv,
                    generator=generator,
                    scorer=scorer,
                    stdin=io.StringIO(stdin_text or ""),
                    stdout=stdout,
                    stderr=stderr,
                )
                self.assertEqual(code, 2)
                self.assertEqual(stdout.getvalue(), "")
                self.assertNotEqual(stderr.getvalue().strip(), "")

    def test_missing_stats_returns_code_3(self):
        class BrokenScorer:
            def score_distractors(self, distractors, problem_type_id, dataset_id):
                raise StatsUnavailableError("không có thống kê")

        stdout = io.StringIO()
        stderr = io.StringIO()
        code = main(
            [],
            generator=fakes.FakeGenerator([fakes.make_branch("7")]),
            scorer=BrokenScorer(),
            stdin=io.StringIO(json.dumps(payload(), ensure_ascii=False)),
            stdout=stdout,
            stderr=stderr,
        )
        self.assertEqual(code, 3)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("thống kê", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
