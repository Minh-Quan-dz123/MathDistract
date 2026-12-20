import tempfile
import unittest
from pathlib import Path

from math_distractors.question_generation import (
    GenerationOutcome,
    QuestionGenerator,
    Request,
    generate_questions,
    parse_request,
)
from math_distractors.question_generation import generator as gen_module

from . import fakes


def make_generator(root, llm, labeler, **kwargs):
    problem_types, levels = fakes.small_levels(root)
    return QuestionGenerator(
        llm=llm,
        labeler=labeler,
        problem_types=problem_types,
        levels=levels,
        **kwargs,
    )


class ParseRequestTests(unittest.TestCase):
    def test_defaults_with_only_level(self):
        request = parse_request({"level": 8})
        self.assertEqual(request.level, 8)
        self.assertEqual(request.count, 1)
        self.assertEqual(request.difficulty, "THONG_HIEU")
        self.assertIsNone(request.topic_id)
        self.assertIsNone(request.problem_type_id)
        self.assertIsNone(request.seed)

    def test_full_request(self):
        request = parse_request(
            {
                "level": 8,
                "count": 2,
                "topic_id": fakes.SMALL_LEVEL_8_TOPIC,
                "problem_type_id": "PT_ALPHA",
                "difficulty": "VAN_DUNG",
                "seed": 42,
            }
        )
        self.assertEqual(request.count, 2)
        self.assertEqual(request.seed, 42)
        self.assertEqual(request.difficulty, "VAN_DUNG")

    def test_bad_requests_raise(self):
        cases = [
            {},
            {"level": True},
            {"level": "8"},
            {"level": 4},
            {"level": 10},
            {"level": 8, "count": 0},
            {"level": 8, "count": 21},
            {"level": 8, "count": True},
            {"level": 8, "difficulty": "KHO"},
            {"level": 8, "unknown": 1},
            {"level": 8, "seed": True},
            {"level": 8, "topic_id": ""},
        ]
        for payload in cases:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_request(payload)


class QuestionLoopTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_success_flow_and_pinned_problem_type(self):
        llm = fakes.FakeQuestionLLM(
            [
                fakes.generated_response(question="Đề mới cho dạng A.", answer="4"),
                fakes.solve_response("4"),
            ]
        )
        labeler = fakes.FakeCandidateLabeler(fakes.label_matches("PT_ALPHA"))
        generator = make_generator(self.root, llm, labeler)
        outcome = generator.generate(
            Request(level=8, problem_type_id="PT_ALPHA", difficulty="NHAN_BIET")
        )

        self.assertEqual(outcome.failed, [])
        self.assertEqual(len(outcome.accepted), 1)
        item = outcome.accepted[0]
        self.assertEqual(item.question, "Đề mới cho dạng A.")
        self.assertEqual(item.solution, ("Bước 1.", "Bước 2."))
        self.assertEqual(item.answer, "4")
        self.assertEqual(item.problem_type_id, "PT_ALPHA")
        self.assertEqual(item.topic_id, fakes.SMALL_LEVEL_8_TOPIC)
        self.assertEqual(item.level, 8)
        self.assertEqual(item.difficulty, "NHAN_BIET")
        self.assertEqual(
            item.verification,
            {"answer_check": "passed", "type_rank": 1, "attempts": 1},
        )
        self.assertEqual(len(llm.calls), 2)
        self.assertIn("Lớp: 8", llm.calls[0]["user"])
        self.assertIn("NHAN_BIET", llm.calls[0]["user"])
        self.assertIn("Ví dụ A1.", llm.calls[0]["user"])
        self.assertEqual(llm.calls[0]["temperature"], 0.9)
        self.assertEqual(llm.calls[1]["temperature"], 0.0)

    def test_answer_check_uses_answers_equal_and_retries(self):
        llm = fakes.FakeQuestionLLM(
            [
                fakes.generated_response(question="Câu 1.", answer="45"),
                fakes.solve_response("45.0"),
            ]
        )
        labeler = fakes.FakeCandidateLabeler(fakes.label_matches("PT_ALPHA"))
        outcome = make_generator(self.root, llm, labeler).generate(
            Request(level=8, problem_type_id="PT_ALPHA")
        )
        self.assertEqual(len(outcome.accepted), 1)
        self.assertEqual(outcome.accepted[0].answer, "45")
        self.assertEqual(outcome.accepted[0].attempts, 1)

        llm = fakes.FakeQuestionLLM(
            [
                fakes.generated_response(question="Câu 1.", answer="45"),
                fakes.solve_response("45.5"),
                fakes.generated_response(question="Câu 2.", answer="45"),
                fakes.solve_response("45"),
            ]
        )
        outcome = make_generator(self.root, llm, labeler).generate(
            Request(level=8, problem_type_id="PT_ALPHA")
        )
        self.assertEqual(len(outcome.accepted), 1)
        self.assertEqual(outcome.accepted[0].question, "Câu 2.")
        self.assertEqual(outcome.accepted[0].attempts, 2)

    def test_mismatch_exhausts_attempts(self):
        responses = []
        for _ in range(3):
            responses.extend(
                [
                    fakes.generated_response(question="Câu 1.", answer="45"),
                    fakes.solve_response("45.5"),
                ]
            )
        llm = fakes.FakeQuestionLLM(responses)
        labeler = fakes.FakeCandidateLabeler(fakes.label_matches("PT_ALPHA"))
        outcome = make_generator(self.root, llm, labeler).generate(
            Request(level=8, problem_type_id="PT_ALPHA")
        )
        self.assertEqual(outcome.accepted, [])
        self.assertEqual(len(outcome.failed), 1)
        self.assertEqual(outcome.failed[0].reason, gen_module.REASON_ANSWER_MISMATCH)
        self.assertEqual(outcome.failed[0].attempts, 3)

    def test_parse_failure_then_next_loop_still_runs(self):
        llm = fakes.FakeQuestionLLM(
            [
                {"questions": [{"question": "Thiếu trường"}]},
                {"questions": [{"question": "Thiếu trường"}]},
                {"questions": [{"question": "Thiếu trường"}]},
                fakes.generated_response(question="Câu hợp lệ.", answer="4"),
                fakes.solve_response("4"),
            ]
        )
        labeler = fakes.FakeCandidateLabeler(fakes.label_matches("PT_ALPHA"))
        outcome = make_generator(self.root, llm, labeler).generate(
            Request(level=8, problem_type_id="PT_ALPHA", count=2)
        )
        self.assertEqual(len(outcome.failed), 1)
        self.assertEqual(outcome.failed[0].reason, gen_module.REASON_UNPARSEABLE)
        self.assertEqual(len(outcome.accepted), 1)
        self.assertEqual(outcome.accepted[0].question, "Câu hợp lệ.")

    def test_duplicate_example_and_same_request_question(self):
        llm = fakes.FakeQuestionLLM(
            [
                fakes.generated_response(question="Ví dụ A1.", answer="4"),
                fakes.generated_response(question="Ví dụ A1.", answer="4"),
                fakes.generated_response(question="Ví dụ A1.", answer="4"),
            ]
        )
        labeler = fakes.FakeCandidateLabeler(fakes.label_matches("PT_ALPHA"))
        outcome = make_generator(self.root, llm, labeler).generate(
            Request(level=8, problem_type_id="PT_ALPHA", count=1)
        )
        self.assertEqual(outcome.accepted, [])
        self.assertEqual(outcome.failed[0].reason, gen_module.REASON_DUPLICATE)

        llm = fakes.FakeQuestionLLM(
            [
                fakes.generated_response(question="Câu mới.", answer="4"),
                fakes.solve_response("4"),
                fakes.generated_response(question="Câu mới.", answer="4"),
                fakes.generated_response(question="Câu khác.", answer="4"),
                fakes.solve_response("4"),
            ]
        )
        outcome = make_generator(self.root, llm, labeler).generate(
            Request(level=8, problem_type_id="PT_ALPHA", count=2)
        )
        self.assertEqual(len(outcome.accepted), 2)
        self.assertEqual(outcome.accepted[1].attempts, 2)

    def test_type_rank_from_top3(self):
        for rank in (1, 2, 3):
            with self.subTest(rank=rank):
                labels = ["PT_OTHER"] * (rank - 1) + ["PT_ALPHA"]
                llm = fakes.FakeQuestionLLM(
                    [
                        fakes.generated_response(question=f"Câu hạng {rank}."),
                        fakes.solve_response("4"),
                    ]
                )
                labeler = fakes.FakeCandidateLabeler(fakes.label_matches(*labels))
                outcome = make_generator(self.root, llm, labeler).generate(
                    Request(level=8, problem_type_id="PT_ALPHA")
                )
                self.assertEqual(outcome.accepted[0].type_rank, rank)

    def test_type_rank_four_is_rejected(self):
        responses = []
        for _ in range(3):
            responses.extend(
                [
                    fakes.generated_response(question="Câu ngoài top 3."),
                    fakes.solve_response("4"),
                ]
            )
        llm = fakes.FakeQuestionLLM(responses)
        labeler = fakes.FakeCandidateLabeler(
            fakes.label_matches("PT_X", "PT_Y", "PT_Z", "PT_ALPHA")
        )
        outcome = make_generator(self.root, llm, labeler).generate(
            Request(level=8, problem_type_id="PT_ALPHA")
        )
        self.assertEqual(outcome.accepted, [])
        self.assertEqual(outcome.failed[0].reason, gen_module.REASON_WRONG_TYPE)

    def test_seed_order_and_pool_exhaustion(self):
        def make_run():
            responses = []
            for index in range(4):
                responses.extend(
                    [
                        fakes.generated_response(
                            question=f"Câu độc nhất số {index}.", answer="4"
                        ),
                        fakes.solve_response("4"),
                    ]
                )
            llm = fakes.FakeQuestionLLM(responses)
            labeler = fakes.FakeCandidateLabeler(
                fakes.label_matches("PT_ALPHA", "PT_BETA", "PT_GAMMA")
            )
            generator = make_generator(self.root, llm, labeler)
            outcome = generator.generate(Request(level=9, count=4, seed=7))
            return [item.problem_type_id for item in outcome.accepted]

        first = make_run()
        second = make_run()
        self.assertEqual(len(first), 4)
        self.assertEqual(first, second)
        self.assertEqual(len(set(first[:3])), 3)

    def test_invalid_combination_fails_before_llm(self):
        llm = fakes.FakeQuestionLLM([])
        labeler = fakes.FakeCandidateLabeler(fakes.label_matches("PT_ALPHA"))
        generator = make_generator(self.root, llm, labeler)
        with self.assertRaises(ValueError):
            generator.generate(
                Request(
                    level=8,
                    topic_id=fakes.SMALL_LEVEL_9_TOPIC,
                    problem_type_id="PT_ALPHA",
                )
            )
        self.assertEqual(llm.calls, [])


class GenerateQuestionsResultTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_result_contract_and_pinned_branch_flow(self):
        llm = fakes.FakeQuestionLLM(
            [
                fakes.generated_response(question="Đề mới.", answer="4"),
                fakes.solve_response("4"),
            ]
        )
        labeler = fakes.FakeCandidateLabeler(fakes.label_matches("PT_ALPHA"))
        question_generator = make_generator(self.root, llm, labeler)
        generator = fakes.FakeGenerator(
            [
                fakes.make_branch(
                    "7", problem_type_id="PT_ALPHA", error_id=fakes.SMALL_ERROR_ID
                )
            ],
            problem_type="PT_ALPHA",
        )
        scorer = fakes.FakeScorer({fakes.SMALL_ERROR_ID: (0.2, 0.3)})
        result = generate_questions(
            {"level": 8, "problem_type_id": "PT_ALPHA"},
            question_generator=question_generator,
            generator=generator,
            scorer=scorer,
            root=self.root,
        )

        self.assertEqual(result["contract_version"], 1)
        self.assertEqual(result["mode"], "generate")
        self.assertEqual(result["level"], 8)
        self.assertEqual(result["difficulty"], "THONG_HIEU")
        self.assertEqual(result["failed"], [])
        self.assertEqual(len(result["questions"]), 1)
        question = result["questions"][0]
        self.assertEqual(
            list(question),
            [
                "question",
                "solution",
                "answer",
                "problem_type_id",
                "topic_id",
                "level",
                "difficulty",
                "data_source",
                "verification",
                "ranked",
                "rejected",
            ],
        )
        self.assertEqual(question["data_source"], "simulated")
        self.assertEqual(question["problem_type_id"], "PT_ALPHA")
        self.assertEqual(question["topic_id"], fakes.SMALL_LEVEL_8_TOPIC)
        self.assertEqual(question["verification"]["answer_check"], "passed")
        self.assertEqual(question["ranked"][0]["rank"], 1)
        self.assertEqual(question["ranked"][0]["final_answer"], "7")
        self.assertEqual(generator.seen[0].problem_type_id, "PT_ALPHA")
        self.assertEqual(generator.label_calls, [])

    def test_failed_questions_reported(self):
        outcome = GenerationOutcome(
            accepted=[],
            failed=[gen_module.FailedItem("PT_ALPHA", "SAI_DANG_BAI", 3)],
        )
        question_generator = fakes.FakeQuestionGenerator(outcome)
        generator = fakes.FakeGenerator([])
        scorer = fakes.FakeScorer()
        result = generate_questions(
            {"level": 8},
            question_generator=question_generator,
            generator=generator,
            scorer=scorer,
            root=self.root,
        )
        self.assertEqual(
            result["failed"],
            [
                {
                    "problem_type_id": "PT_ALPHA",
                    "reason": "SAI_DANG_BAI",
                    "attempts": 3,
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
