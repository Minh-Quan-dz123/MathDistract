import io
import json
import tempfile
import unittest
from pathlib import Path

from math_distractors.__main__ import main
from math_distractors.call_api_and_prompt.llm import LLMConfigError, LLMError
from math_distractors.question_generation import (
    GeneratedItem,
    GenerationOutcome,
    QuestionGenerator,
)
from math_distractors.question_generation.levels import load_level_catalog
from math_distractors.scoring import StatsUnavailableError

from . import fakes

GENERATE_REQUEST = {"level": 8, "problem_type_id": "PT_ALPHA", "count": 1}
ACCEPTED_ITEM = GeneratedItem(
    question="Đề mới.",
    solution=("Bước 1.",),
    answer="4",
    problem_type_id="PT_ALPHA",
    topic_id=fakes.SMALL_LEVEL_8_TOPIC,
    level=8,
    difficulty="THONG_HIEU",
    type_rank=1,
    attempts=1,
)


def make_distractor_fakes():
    generator = fakes.FakeGenerator(
        [
            fakes.make_branch(
                "7",
                problem_type_id="PT_ALPHA",
                error_id=fakes.SMALL_ERROR_ID,
            )
        ],
        problem_type="PT_ALPHA",
    )
    scorer = fakes.FakeScorer({fakes.SMALL_ERROR_ID: (0.2, 0.3)})
    return generator, scorer


class GenerateCliTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        fakes.write_small_catalog(self.root)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_reads_request_from_stdin_and_prints_json(self):
        question_generator = fakes.FakeQuestionGenerator(
            GenerationOutcome(accepted=[ACCEPTED_ITEM], failed=[])
        )
        generator, scorer = make_distractor_fakes()
        stdout = io.StringIO()
        stderr = io.StringIO()
        code = main(
            ["generate"],
            generator=generator,
            scorer=scorer,
            question_generator=question_generator,
            stdin=io.StringIO(json.dumps(GENERATE_REQUEST, ensure_ascii=False)),
            stdout=stdout,
            stderr=stderr,
            root=self.root,
        )
        self.assertEqual(code, 0)
        self.assertEqual(stderr.getvalue(), "")
        output = json.loads(stdout.getvalue())
        self.assertEqual(output["mode"], "generate")
        self.assertEqual(output["questions"][0]["problem_type_id"], "PT_ALPHA")
        self.assertEqual(output["questions"][0]["ranked"][0]["final_answer"], "7")
        self.assertIn('\n  "mode": "generate"', stdout.getvalue())
        self.assertEqual(question_generator.calls[0].level, 8)

    def test_reads_request_from_file(self):
        question_generator = fakes.FakeQuestionGenerator()
        generator, scorer = make_distractor_fakes()
        path = self.root / "yeucau.json"
        path.write_text(json.dumps(GENERATE_REQUEST), encoding="utf-8")
        stdout = io.StringIO()
        stderr = io.StringIO()
        code = main(
            ["generate", "--input", str(path)],
            generator=generator,
            scorer=scorer,
            question_generator=question_generator,
            stdout=stdout,
            stderr=stderr,
            root=self.root,
        )
        self.assertEqual(code, 0)
        self.assertEqual(stderr.getvalue(), "")
        output = json.loads(stdout.getvalue())
        self.assertEqual(output["questions"], [])
        self.assertEqual(output["failed"], [])

    def test_bad_requests_return_code_2_without_stdout(self):
        generator, scorer = make_distractor_fakes()
        cases = [
            {"count": 1},
            {"level": 8, "unknown": 1},
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                question_generator = fakes.FakeQuestionGenerator()
                stdout = io.StringIO()
                stderr = io.StringIO()
                code = main(
                    ["generate"],
                    generator=generator,
                    scorer=scorer,
                    question_generator=question_generator,
                    stdin=io.StringIO(json.dumps(payload)),
                    stdout=stdout,
                    stderr=stderr,
                    root=self.root,
                )
                self.assertEqual(code, 2)
                self.assertEqual(stdout.getvalue(), "")
                self.assertNotEqual(stderr.getvalue().strip(), "")
                self.assertEqual(question_generator.calls, [])

    def test_wrong_level_problem_type_rejected_before_llm(self):
        llm = fakes.FakeQuestionLLM([])
        labeler = fakes.FakeCandidateLabeler([])
        problem_types = json.loads(
            (self.root / "data" / "labels" / "problem_types.json").read_text(
                encoding="utf-8"
            )
        )
        question_generator = QuestionGenerator(
            llm=llm,
            labeler=labeler,
            problem_types=problem_types,
            levels=load_level_catalog(self.root, problem_types),
        )
        distractor, scorer = make_distractor_fakes()
        stdout = io.StringIO()
        stderr = io.StringIO()
        code = main(
            ["generate"],
            generator=distractor,
            scorer=scorer,
            question_generator=question_generator,
            stdin=io.StringIO(json.dumps({"level": 8, "problem_type_id": "PT_GAMMA"})),
            stdout=stdout,
            stderr=stderr,
            root=self.root,
        )
        self.assertEqual(code, 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(llm.calls, [])

    def test_error_codes_and_no_secret_leak(self):
        generator, scorer = make_distractor_fakes()
        cases = [
            (LLMConfigError("thiếu biến môi trường MATHDISTRACT_LLM_API_KEY"), 2),
            (LLMError("lỗi mạng"), 1),
        ]
        for error, expected_code in cases:
            with self.subTest(error=type(error).__name__):
                stdout = io.StringIO()
                stderr = io.StringIO()
                code = main(
                    ["generate"],
                    generator=generator,
                    scorer=scorer,
                    question_generator=fakes.FakeQuestionGenerator(error=error),
                    stdin=io.StringIO(json.dumps({"level": 8})),
                    stdout=stdout,
                    stderr=stderr,
                    root=self.root,
                )
                self.assertEqual(code, expected_code)
                self.assertEqual(stdout.getvalue(), "")
                self.assertNotIn("sk-bi-mat", stderr.getvalue())

        class BrokenScorer:
            def score_distractors(self, distractors, problem_type_id, dataset_id):
                raise StatsUnavailableError("không có thống kê")

        stdout = io.StringIO()
        stderr = io.StringIO()
        code = main(
            ["generate"],
            generator=generator,
            scorer=BrokenScorer(),
            question_generator=fakes.FakeQuestionGenerator(
                GenerationOutcome(accepted=[ACCEPTED_ITEM], failed=[])
            ),
            stdin=io.StringIO(json.dumps({"level": 8})),
            stdout=stdout,
            stderr=stderr,
            root=self.root,
        )
        self.assertEqual(code, 3)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("thống kê", stderr.getvalue())

    def test_old_input_mode_still_works(self):
        generator, scorer = make_distractor_fakes()
        stdout = io.StringIO()
        stderr = io.StringIO()
        payload = {
            "question": "Giải phương trình 2x + 3 = 11.",
            "solution": ["2x + 3 = 11", "x = 4"],
            "answer": "4",
        }
        code = main(
            [],
            generator=generator,
            scorer=scorer,
            stdin=io.StringIO(json.dumps(payload, ensure_ascii=False)),
            stdout=stdout,
            stderr=stderr,
            root=self.root,
        )
        self.assertEqual(code, 0)
        self.assertNotIn("mode", json.loads(stdout.getvalue()))
        self.assertEqual(json.loads(stdout.getvalue())["data_source"], "simulated")


if __name__ == "__main__":
    unittest.main()
