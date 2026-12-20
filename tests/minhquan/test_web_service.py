import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from math_distractors.call_api_and_prompt.llm import LLMConfigError
from math_distractors.question_generation import (
    GeneratedItem,
    GenerationOutcome,
    Request,
)
from math_distractors.web import WebService

from . import fakes


def make_outcome():
    return GenerationOutcome(
        accepted=[
            GeneratedItem(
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
        ],
        failed=[],
    )


def make_service(root, **overrides):
    generator = overrides.pop(
        "generator",
        fakes.FakeGenerator(
            [
                fakes.make_branch(
                    "7",
                    problem_type_id="PT_ALPHA",
                    error_id=fakes.SMALL_ERROR_ID,
                )
            ]
        ),
    )
    scorer = overrides.pop(
        "scorer", fakes.FakeScorer({fakes.SMALL_ERROR_ID: (0.2, 0.3)})
    )
    question_generator = overrides.pop(
        "question_generator", fakes.FakeQuestionGenerator(make_outcome())
    )
    return WebService(
        root=Path(root),
        generator=generator,
        scorer=scorer,
        question_generator=question_generator,
        **overrides,
    )


VALID_DISTRACTOR_PAYLOAD = {
    "question": fakes.QUESTION,
    "solution": fakes.SOLUTION,
    "answer": fakes.ANSWER,
}


class WebServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        fakes.write_small_catalog(self.root)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_catalog_groups_topics_and_filters_empty_grades(self):
        catalog = make_service(self.root).catalog()
        self.assertEqual(catalog["levels"], [5, 6, 7, 8, 9])
        self.assertEqual(catalog["min_count"], 1)
        self.assertEqual(catalog["max_count"], 20)
        self.assertEqual(
            catalog["difficulties"], ["NHAN_BIET", "THONG_HIEU", "VAN_DUNG"]
        )
        self.assertEqual(
            [t["topic_id"] for t in catalog["topics"]],
            [fakes.SMALL_LEVEL_8_TOPIC, fakes.SMALL_LEVEL_9_TOPIC],
        )
        topic8 = catalog["topics"][0]
        self.assertEqual(topic8["name"], "Chủ đề 8")
        self.assertEqual(topic8["grades"], [8, 9])
        self.assertEqual(
            [(p["problem_type_id"], p["grades"]) for p in topic8["problem_types"]],
            [("PT_ALPHA", [8, 9]), ("PT_BETA", [8, 9])],
        )
        self.assertEqual(
            topic8["problem_types"][0]["name"],
            "Dạng A",
        )
        topic9 = catalog["topics"][1]
        self.assertEqual(topic9["name"], "Chủ đề 9")
        self.assertEqual(topic9["grades"], [9])

    def test_catalog_is_cached(self):
        service = make_service(self.root)
        first = service.catalog()
        second = service.catalog()
        self.assertIs(first, second)

    def test_catalog_falls_back_to_ids_when_names_missing(self):
        labels = self.root / "data" / "labels"
        (labels / "problem_types.json").write_text(
            '[{"problem_type_id": "PT_ALPHA", "topic_id": "TOPIC_8"}]',
            encoding="utf-8",
        )
        (labels / "levels.json").write_text(
            '{"version": 1, "topic_grades": {"TOPIC_8": [8, 9]}}',
            encoding="utf-8",
        )
        catalog = make_service(self.root).catalog()
        topic = catalog["topics"][0]
        self.assertEqual(topic["name"], "TOPIC_8")
        self.assertEqual(topic["problem_types"][0]["name"], "PT_ALPHA")

    def test_run_distractors_returns_build_result(self):
        service = make_service(self.root)
        result = service.run_distractors(VALID_DISTRACTOR_PAYLOAD)
        self.assertEqual(result["data_source"], "simulated")
        self.assertEqual(result["problem_type_id"], "PT_ALPHA")
        self.assertEqual(result["ranked"][0]["final_answer"], "7")
        self.assertIsInstance(result["input"]["solution"], list)

    def test_run_distractors_rejects_non_mapping(self):
        service = make_service(self.root)
        with self.assertRaises(ValueError) as ctx:
            service.run_distractors(["not", "a", "mapping"])
        self.assertEqual(
            str(ctx.exception), "dữ liệu gửi lên phải là một đối tượng JSON"
        )

    def test_run_distractors_rejects_unknown_fields(self):
        service = make_service(self.root)
        payload = dict(VALID_DISTRACTOR_PAYLOAD)
        payload["extra"] = 1
        payload["another"] = 2
        with self.assertRaises(ValueError) as ctx:
            service.run_distractors(payload)
        self.assertEqual(str(ctx.exception), "trường lạ trong yêu cầu: another, extra")

    def test_run_distractors_rejects_missing_fields_in_order(self):
        service = make_service(self.root)
        with self.assertRaises(ValueError) as ctx:
            service.run_distractors({"solution": ["b"]})
        self.assertEqual(str(ctx.exception), "thiếu trường: question, answer")
        generator = fakes.FakeGenerator([])
        service = make_service(self.root, generator=generator)
        with self.assertRaises(ValueError):
            service.run_distractors({"question": "a"})
        self.assertEqual(generator.seen, [])

    def test_run_distractors_validates_field_types(self):
        service = make_service(self.root)
        cases = [
            (
                {"question": " ", "solution": ["b"], "answer": "1"},
                "question phải là chuỗi không rỗng",
            ),
            (
                {"question": "a", "solution": ["b"], "answer": 1},
                "answer phải là chuỗi không rỗng",
            ),
            (
                {"question": "a", "solution": [], "answer": "1"},
                "solution phải là danh sách bước giải không rỗng",
            ),
            (
                {"question": "a", "solution": ["b", ""], "answer": "1"},
                "solution phải là danh sách bước giải không rỗng",
            ),
            (
                {"question": "a", "solution": "b", "answer": "1"},
                "solution phải là danh sách bước giải không rỗng",
            ),
        ]
        for payload, message in cases:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError) as ctx:
                    service.run_distractors(payload)
                self.assertEqual(str(ctx.exception), message)

    def test_run_generate_returns_generate_result(self):
        generator = fakes.FakeGenerator(
            [
                fakes.make_branch(
                    "7",
                    problem_type_id="PT_ALPHA",
                    error_id=fakes.SMALL_ERROR_ID,
                )
            ]
        )
        outcome = make_outcome()
        question_generator = fakes.FakeQuestionGenerator(outcome)
        service = make_service(
            self.root, generator=generator, question_generator=question_generator
        )
        result = service.run_generate(
            {"level": 8, "problem_type_id": "PT_ALPHA", "count": 1}
        )
        self.assertEqual(result["mode"], "generate")
        self.assertEqual(result["questions"][0]["data_source"], "simulated")
        self.assertEqual(result["questions"][0]["ranked"][0]["final_answer"], "7")
        self.assertEqual(generator.seen[0].problem_type_id, "PT_ALPHA")
        self.assertEqual(
            question_generator.calls[0],
            Request(level=8, count=1, problem_type_id="PT_ALPHA"),
        )

    def test_run_generate_rejects_invalid_combination_before_generator(self):
        question_generator = fakes.FakeQuestionGenerator(make_outcome())
        service = make_service(self.root, question_generator=question_generator)
        with self.assertRaises(ValueError) as ctx:
            service.run_generate({"level": 8, "problem_type_id": "PT_GAMMA"})
        self.assertIn("không áp dụng cho lớp 8", str(ctx.exception))
        self.assertEqual(question_generator.calls, [])

    def test_run_generate_rejects_bad_request_before_builders(self):
        question_generator = fakes.FakeQuestionGenerator(make_outcome())
        service = WebService(
            root=self.root,
            generator=None,
            scorer=None,
            question_generator=question_generator,
        )
        with mock.patch(
            "math_distractors.web.service.build_default_generator"
        ) as build:
            with self.assertRaises(ValueError) as ctx:
                service.run_generate({"level": 4})
            self.assertIn("5-9", str(ctx.exception))
        build.assert_not_called()
        self.assertEqual(question_generator.calls, [])

    def test_lazy_generator_reuses_llm_and_labeler(self):
        fake_generator = fakes.FakeGenerator(
            [
                fakes.make_branch(
                    "7",
                    problem_type_id="PT_ALPHA",
                    error_id=fakes.SMALL_ERROR_ID,
                )
            ]
        )
        fake_generator.llm = object()
        fake_generator.labeler = object()
        fake_question_generator = fakes.FakeQuestionGenerator(make_outcome())
        service = WebService(
            root=self.root,
            generator=fake_generator,
            scorer=fakes.FakeScorer({fakes.SMALL_ERROR_ID: (0.2, 0.3)}),
            question_generator=None,
        )
        with mock.patch(
            "math_distractors.web.service.build_question_generator",
            return_value=fake_question_generator,
        ) as builder:
            result = service.run_generate({"level": 8, "problem_type_id": "PT_ALPHA"})
        self.assertEqual(result["mode"], "generate")
        builder.assert_called_once_with(
            root=self.root,
            llm=fake_generator.llm,
            labeler=fake_generator.labeler,
        )
        self.assertEqual(len(fake_question_generator.calls), 1)

    def test_lazy_generator_created_once_for_distractors(self):
        service = WebService(root=self.root, generator=None, scorer=None)
        built_generator = fakes.FakeGenerator(
            [
                fakes.make_branch(
                    "7",
                    problem_type_id="PT_ALPHA",
                    error_id=fakes.SMALL_ERROR_ID,
                )
            ]
        )
        built_scorer = fakes.FakeScorer({fakes.SMALL_ERROR_ID: (0.2, 0.3)})
        with (
            mock.patch(
                "math_distractors.web.service.build_default_generator",
                return_value=built_generator,
            ) as build_generator,
            mock.patch(
                "math_distractors.web.service.ProbabilityScorer",
                return_value=built_scorer,
            ) as build_scorer,
        ):
            first = service.run_distractors(VALID_DISTRACTOR_PAYLOAD)
            second = service.run_distractors(VALID_DISTRACTOR_PAYLOAD)
        self.assertEqual(first["problem_type_id"], "PT_ALPHA")
        self.assertEqual(second["problem_type_id"], "PT_ALPHA")
        build_generator.assert_called_once_with(root=self.root, max_methods=2)
        build_scorer.assert_called_once_with(root=self.root)

    def test_requests_are_serialised(self):
        entered = threading.Event()
        release = threading.Event()
        order = []
        original_generate = fakes.FakeGenerator.generate

        class SlowGenerator(fakes.FakeGenerator):
            def generate(self, q):
                order.append(("start", q.question))
                if q.question == "first":
                    entered.set()
                    release.wait(timeout=5)
                order.append(("end", q.question))
                return original_generate(self, q)

        generator = SlowGenerator(
            [
                fakes.make_branch(
                    "7",
                    problem_type_id="PT_ALPHA",
                    error_id=fakes.SMALL_ERROR_ID,
                )
            ]
        )
        service = make_service(self.root, generator=generator)
        errors = []

        def call(question):
            try:
                service.run_distractors(
                    {
                        "question": question,
                        "solution": ["b"],
                        "answer": "1",
                    }
                )
            except Exception as exc:  # pragma: no cover - surfaced in assertion
                errors.append(exc)

        first = threading.Thread(target=call, args=("first",))
        second = threading.Thread(target=call, args=("second",))
        first.start()
        self.assertTrue(entered.wait(timeout=5))
        second.start()
        threading.Event().wait(0.1)
        self.assertEqual(order, [("start", "first")])
        release.set()
        first.join(timeout=5)
        second.join(timeout=5)
        self.assertEqual(errors, [])
        self.assertEqual(
            order,
            [
                ("start", "first"),
                ("end", "first"),
                ("start", "second"),
                ("end", "second"),
            ],
        )

    def test_llm_config_error_propagates(self):
        question_generator = fakes.FakeQuestionGenerator(
            error=LLMConfigError("thiếu MATHDISTRACT_LLM_API_KEY")
        )
        service = make_service(self.root, question_generator=question_generator)
        with self.assertRaises(LLMConfigError):
            service.run_generate({"level": 8, "problem_type_id": "PT_ALPHA"})


if __name__ == "__main__":
    unittest.main()
