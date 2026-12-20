import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from math_distractors.call_api_and_prompt.llm import LLMConfigError, LLMError
from math_distractors.question_generation import (
    GeneratedItem,
    GenerationOutcome,
)
from math_distractors.scoring import StatsUnavailableError

from . import fakes

try:
    from math_distractors.web.app import create_app
except ImportError:
    create_app = None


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


def make_fakes():
    generator = fakes.FakeGenerator(
        [
            fakes.make_branch(
                "7",
                problem_type_id="PT_ALPHA",
                error_id=fakes.SMALL_ERROR_ID,
            )
        ]
    )
    scorer = fakes.FakeScorer({fakes.SMALL_ERROR_ID: (0.2, 0.3)})
    question_generator = fakes.FakeQuestionGenerator(make_outcome())
    return generator, scorer, question_generator


@unittest.skipIf(create_app is None, "cần Flask (extra web)")
class WebAppTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        fakes.write_small_catalog(self.root)
        self.generator, self.scorer, self.question_generator = make_fakes()
        self.app = create_app(
            root=self.root,
            generator=self.generator,
            scorer=self.scorer,
            question_generator=self.question_generator,
        )
        self.client = self.app.test_client()

    def tearDown(self):
        self.temp_dir.cleanup()

    def make_app(self, **overrides):
        generator = overrides.pop("generator", self.generator)
        scorer = overrides.pop("scorer", self.scorer)
        question_generator = overrides.pop(
            "question_generator", self.question_generator
        )
        app = create_app(
            root=self.root,
            generator=generator,
            scorer=scorer,
            question_generator=question_generator,
            **overrides,
        )
        return app.test_client()

    def test_index_renders_both_modes(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        for needle in (
            "MathDistract",
            "Dữ liệu mô phỏng",
            "form-existing",
            "form-generate",
            "tab-existing",
            "tab-generate",
            "styles.css",
            "app.js",
        ):
            self.assertIn(needle, html)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)

    def test_catalog_endpoint(self):
        response = self.client.get("/api/catalog")
        self.assertEqual(response.status_code, 200)
        self.assertIn("application/json", response.content_type)
        data = response.get_json()
        self.assertEqual(data["levels"], [5, 6, 7, 8, 9])
        self.assertEqual(data["min_count"], 1)
        self.assertEqual(data["max_count"], 20)
        self.assertEqual(data["difficulties"], ["NHAN_BIET", "THONG_HIEU", "VAN_DUNG"])
        self.assertEqual(
            [topic["topic_id"] for topic in data["topics"]],
            [fakes.SMALL_LEVEL_8_TOPIC, fakes.SMALL_LEVEL_9_TOPIC],
        )
        topic8 = data["topics"][0]
        self.assertEqual(topic8["name"], "Chủ đề 8")
        self.assertEqual(topic8["grades"], [8, 9])
        self.assertEqual(
            [(p["problem_type_id"], p["grades"]) for p in topic8["problem_types"]],
            [("PT_ALPHA", [8, 9]), ("PT_BETA", [8, 9])],
        )
        self.assertEqual(topic8["problem_types"][0]["name"], "Dạng A")

    def test_distractors_endpoint_success(self):
        response = self.client.post(
            "/api/distractors",
            json={
                "question": "Giải phương trình 2x + 3 = 11.",
                "solution": ["2x = 8", "x = 4"],
                "answer": "4",
            },
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["contract_version"], 1)
        self.assertEqual(data["data_source"], "simulated")
        self.assertEqual(data["problem_type_id"], "PT_ALPHA")
        self.assertEqual(data["ranked"][0]["final_answer"], "7")
        self.assertIsInstance(data["rejected"], list)

    def test_distractors_endpoint_rejects_bad_requests(self):
        cases = [
            (
                {"json": {"question": "a", "solution": ["b"]}},
                "thiếu trường",
            ),
            (
                {"json": {"question": "a", "solution": [], "answer": "1"}},
                "solution",
            ),
            (
                {
                    "json": {
                        "question": "a",
                        "solution": ["b"],
                        "answer": "1",
                        "extra": 1,
                    }
                },
                "trường lạ",
            ),
            (
                {"data": "not json", "content_type": "application/json"},
                "đối tượng JSON",
            ),
            (
                {"json": ["not", "an", "object"]},
                "đối tượng JSON",
            ),
        ]
        for kwargs, needle in cases:
            with self.subTest(kwargs=kwargs):
                response = self.client.post("/api/distractors", **kwargs)
                self.assertEqual(response.status_code, 400)
                error = response.get_json()["error"]
                self.assertEqual(error["code"], "invalid_input")
                self.assertTrue(error["message"].startswith("lỗi đầu vào: "))
                self.assertIn(needle, error["message"])
        self.assertEqual(self.generator.seen, [])

    def test_generate_endpoint_success(self):
        response = self.client.post(
            "/api/generate",
            json={"level": 8, "problem_type_id": "PT_ALPHA", "count": 1},
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["mode"], "generate")
        self.assertEqual(data["level"], 8)
        self.assertEqual(data["difficulty"], "THONG_HIEU")
        self.assertEqual(len(data["questions"]), 1)
        question = data["questions"][0]
        for key in (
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
        ):
            self.assertIn(key, question)
        self.assertEqual(question["data_source"], "simulated")
        self.assertEqual(question["verification"]["answer_check"], "passed")
        self.assertEqual(data["failed"], [])
        self.assertEqual(self.generator.seen[0].problem_type_id, "PT_ALPHA")

    def test_generate_endpoint_validates_before_heavy_work(self):
        response = self.client.post(
            "/api/generate",
            json={"level": 8, "problem_type_id": "PT_GAMMA"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn(
            "không áp dụng cho lớp 8", response.get_json()["error"]["message"]
        )
        self.assertEqual(self.question_generator.calls, [])

        response = self.client.post("/api/generate", json={"level": 4})
        self.assertEqual(response.status_code, 400)

        response = self.client.post("/api/generate", json={"level": 8, "unknown": 1})
        self.assertEqual(response.status_code, 400)

    def test_error_mapping_does_not_leak_secrets(self):
        os.environ["MATHDISTRACT_LLM_API_KEY"] = "super-secret-value"
        self.addCleanup(os.environ.pop, "MATHDISTRACT_LLM_API_KEY", None)
        cases = [
            (
                LLMConfigError("thiếu MATHDISTRACT_LLM_API_KEY"),
                503,
                "llm_config",
                "lỗi cấu hình: ",
            ),
            (LLMError("mất kết nối"), 502, "llm_error", "lỗi LLM: "),
        ]
        for error, status, code, prefix in cases:
            with self.subTest(code=code):
                question_generator = fakes.FakeQuestionGenerator(error=error)
                client = self.make_app(question_generator=question_generator)
                response = client.post(
                    "/api/generate",
                    json={"level": 8, "problem_type_id": "PT_ALPHA"},
                )
                self.assertEqual(response.status_code, status)
                body = response.get_data(as_text=True)
                data = response.get_json()
                self.assertEqual(data["error"]["code"], code)
                self.assertTrue(data["error"]["message"].startswith(prefix))
                self.assertNotIn("super-secret-value", body)

    def test_stats_and_os_errors_and_unexpected_error(self):
        cases = [
            (
                StatsUnavailableError("thiếu bảng"),
                500,
                "stats_unavailable",
                "thiếu bảng thống kê: ",
                "thiếu bảng",
            ),
            (OSError("mất tệp"), 500, "io_error", "lỗi hệ thống: ", "mất tệp"),
            (
                RuntimeError("chi tiết nội bộ bí mật"),
                500,
                "internal_error",
                "lỗi máy chủ không xác định",
                None,
            ),
        ]
        for error, status, code, prefix, body_text in cases:
            with self.subTest(code=code):
                question_generator = fakes.FakeQuestionGenerator(error=error)
                client = self.make_app(question_generator=question_generator)
                response = client.post(
                    "/api/generate",
                    json={"level": 8, "problem_type_id": "PT_ALPHA"},
                )
                self.assertEqual(response.status_code, status)
                body = response.get_data(as_text=True)
                data = response.get_json()
                self.assertEqual(data["error"]["code"], code)
                self.assertTrue(data["error"]["message"].startswith(prefix))
                self.assertNotIn("bí mật", body)
                if body_text is not None:
                    self.assertIn(body_text, data["error"]["message"])

    def test_empty_ranked_still_returns_200(self):
        generator = fakes.FakeGenerator([], problem_type="PT_ALPHA")
        scorer = fakes.FakeScorer()
        client = self.make_app(generator=generator, scorer=scorer)
        response = client.post(
            "/api/distractors",
            json={"question": "a", "solution": ["b"], "answer": "1"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["ranked"], [])
        self.assertEqual(data["rejected"], [])

    def test_payload_too_large(self):
        body = b'{"question": "' + b"x" * (1024 * 1024 + 10) + b'"}'
        response = self.client.post(
            "/api/distractors",
            data=body,
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.get_json()["error"]["code"], "payload_too_large")

    def test_frontend_uses_text_content_not_inner_html(self):
        source = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "math_distractors"
            / "web"
            / "static"
            / "app.js"
        ).read_text(encoding="utf-8")
        self.assertNotIn("innerHTML", source)
        payload = "<script>alert(1)</script>"
        response = self.client.post(
            "/api/distractors",
            json={"question": payload, "solution": ["b"], "answer": "1"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["input"]["question"], payload)


class WebCliTests(unittest.TestCase):
    def test_cli_parser_defaults(self):
        from math_distractors.web.__main__ import build_parser

        args = build_parser().parse_args([])
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 8000)
        self.assertEqual(args.max_methods, 2)

    def test_main_reports_missing_flask(self):
        from math_distractors.web.__main__ import main

        stderr = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"math_distractors.web.app": None}),
            contextlib.redirect_stderr(stderr),
        ):
            code = main([])
        self.assertEqual(code, 2)
        message = stderr.getvalue()
        self.assertIn("Thiếu Flask", message)
        self.assertIn(".[web]", message)


if __name__ == "__main__":
    unittest.main()
