"""Dịch vụ web: kiểm tra dữ liệu, gọi pipeline hiện có, khoá tuần tự và cache."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..__main__ import build_result
from ..call_api_and_prompt.catalog import REPOSITORY_ROOT
from ..call_api_and_prompt.pipeline import build_default_generator
from ..question_generation import build_question_generator, generate_questions
from ..question_generation.levels import load_level_catalog, load_problem_types
from ..question_generation.parsing import (
    DIFFICULTIES,
    MAX_COUNT,
    MIN_COUNT,
    parse_request,
)
from ..scoring import ProbabilityScorer

DISTRACTOR_FIELDS = ("question", "solution", "answer")
MAX_PAYLOAD_BYTES = 1024 * 1024


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_distractor_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError("dữ liệu gửi lên phải là một đối tượng JSON")
    unknown = sorted(set(payload) - set(DISTRACTOR_FIELDS))
    if unknown:
        raise ValueError(f"trường lạ trong yêu cầu: {', '.join(unknown)}")
    missing = [field for field in DISTRACTOR_FIELDS if field not in payload]
    if missing:
        raise ValueError(f"thiếu trường: {', '.join(missing)}")
    question = payload["question"]
    if not _is_text(question):
        raise ValueError("question phải là chuỗi không rỗng")
    solution = payload["solution"]
    if (
        not isinstance(solution, list)
        or not solution
        or not all(_is_text(step) for step in solution)
    ):
        raise ValueError("solution phải là danh sách bước giải không rỗng")
    answer = payload["answer"]
    if not _is_text(answer):
        raise ValueError("answer phải là chuỗi không rỗng")
    return {
        "question": question,
        "solution": list(solution),
        "answer": answer,
    }


class WebService:
    """Bọc các luồng sinh đáp án nhiễu và sinh câu hỏi cho web."""

    def __init__(
        self,
        *,
        root: Path = REPOSITORY_ROOT,
        generator: Any | None = None,
        scorer: Any | None = None,
        question_generator: Any | None = None,
        max_methods: int = 2,
    ) -> None:
        self.root = root
        self.max_methods = max_methods
        self._generator = generator
        self._scorer = scorer
        self._question_generator = question_generator
        self._levels: Any | None = None
        self._catalog: dict[str, Any] | None = None
        self._lock = threading.RLock()

    def _ensure_levels(self) -> Any:
        if self._levels is None:
            problem_types = load_problem_types(self.root)
            self._levels = load_level_catalog(self.root, problem_types)
        return self._levels

    def _ensure_distractors(self) -> None:
        if self._generator is None:
            self._generator = build_default_generator(
                root=self.root, max_methods=self.max_methods
            )
        if self._scorer is None:
            self._scorer = ProbabilityScorer(root=self.root)

    def catalog(self) -> dict[str, Any]:
        """Trả danh mục cho dropdown; cache sau lần đầu."""
        with self._lock:
            if self._catalog is not None:
                return self._catalog
            levels = self._ensure_levels()
            records = levels.problem_types
            order: list[str] = []
            by_topic: dict[str, list[dict[str, Any]]] = {}
            for record in records:
                topic_id = str(record["topic_id"])
                problem_type_id = str(record["problem_type_id"])
                if topic_id not in by_topic:
                    order.append(topic_id)
                    by_topic[topic_id] = []
                raw_name = record.get("name")
                name = (
                    raw_name
                    if isinstance(raw_name, str) and raw_name.strip()
                    else problem_type_id
                )
                grades = sorted(levels.grades_by_problem_type[problem_type_id])
                by_topic[topic_id].append(
                    {
                        "problem_type_id": problem_type_id,
                        "name": name,
                        "grades": grades,
                    }
                )
            topics: list[dict[str, Any]] = []
            for topic_id in order:
                items = by_topic[topic_id]
                topic_grades = list(levels.topic_grades.get(topic_id, ()))
                if not topic_grades:
                    continue
                if not any(item["grades"] for item in items):
                    continue
                topic_name = topic_id
                for record in records:
                    if str(record["topic_id"]) != topic_id:
                        continue
                    raw_topic = record.get("topic")
                    if isinstance(raw_topic, str) and raw_topic.strip():
                        topic_name = raw_topic
                        break
                topics.append(
                    {
                        "topic_id": topic_id,
                        "name": topic_name,
                        "grades": topic_grades,
                        "problem_types": items,
                    }
                )
            self._catalog = {
                "levels": [5, 6, 7, 8, 9],
                "min_count": MIN_COUNT,
                "max_count": MAX_COUNT,
                "difficulties": list(DIFFICULTIES),
                "topics": topics,
            }
            return self._catalog

    def run_distractors(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Sinh đáp án nhiễu cho một đề có sẵn."""
        clean = _validate_distractor_payload(payload)
        with self._lock:
            self._ensure_distractors()
            return build_result(
                clean,
                generator=self._generator,
                scorer=self._scorer,
                root=self.root,
            )

    def run_generate(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Sinh câu hỏi theo lớp rồi sinh đáp án nhiễu cho từng câu."""
        request = parse_request(payload)
        with self._lock:
            levels = self._ensure_levels()
            levels.eligible_problem_types(
                request.level,
                topic_id=request.topic_id,
                problem_type_id=request.problem_type_id,
            )
            self._ensure_distractors()
            if self._question_generator is None:
                self._question_generator = build_question_generator(
                    root=self.root,
                    llm=self._generator.llm,
                    labeler=self._generator.labeler,
                )
            return generate_questions(
                payload,
                question_generator=self._question_generator,
                generator=self._generator,
                scorer=self._scorer,
                root=self.root,
            )
