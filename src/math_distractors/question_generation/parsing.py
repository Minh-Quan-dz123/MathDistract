"""Kiểm tra dữ liệu đầu vào của request và đầu ra JSON của LLM."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..answers import normalize_answer

MIN_LEVEL = 5
MAX_LEVEL = 9
MIN_COUNT = 1
MAX_COUNT = 20
DIFFICULTIES = ("NHAN_BIET", "THONG_HIEU", "VAN_DUNG")
REQUEST_FIELDS = frozenset(
    {"level", "count", "topic_id", "problem_type_id", "difficulty", "seed"}
)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class Request:
    """Yêu cầu sinh câu hỏi; chỉ ``level`` là bắt buộc."""

    level: int
    count: int = 1
    topic_id: str | None = None
    problem_type_id: str | None = None
    difficulty: str = "THONG_HIEU"
    seed: int | None = None


def parse_request(payload: Mapping[str, Any]) -> Request:
    """Kiểm tra JSON yêu cầu và trả về ``Request``."""
    if not isinstance(payload, Mapping):
        raise ValueError("yêu cầu phải là một đối tượng JSON")
    unknown = sorted(set(payload) - REQUEST_FIELDS)
    if unknown:
        raise ValueError(f"trường lạ trong yêu cầu: {', '.join(unknown)}")
    if "level" not in payload:
        raise ValueError("thiếu trường level")
    level = payload["level"]
    if not _is_int(level):
        raise ValueError("level phải là số nguyên")
    if not MIN_LEVEL <= level <= MAX_LEVEL:
        raise ValueError("level phải nằm trong khoảng 5-9")

    count = payload.get("count", 1)
    if not _is_int(count):
        raise ValueError("count phải là số nguyên")
    if not MIN_COUNT <= count <= MAX_COUNT:
        raise ValueError("count phải nằm trong khoảng 1-20")

    topic_id = payload.get("topic_id")
    if topic_id is not None:
        if not _is_text(topic_id):
            raise ValueError("topic_id phải là chuỗi không rỗng")
        topic_id = topic_id.strip()

    problem_type_id = payload.get("problem_type_id")
    if problem_type_id is not None:
        if not _is_text(problem_type_id):
            raise ValueError("problem_type_id phải là chuỗi không rỗng")
        problem_type_id = problem_type_id.strip()

    difficulty = payload.get("difficulty", "THONG_HIEU")
    if not isinstance(difficulty, str) or difficulty not in DIFFICULTIES:
        raise ValueError("difficulty phải là một trong: " + ", ".join(DIFFICULTIES))

    seed = payload.get("seed")
    if seed is not None and not _is_int(seed):
        raise ValueError("seed phải là số nguyên")

    return Request(
        level=level,
        count=count,
        topic_id=topic_id,
        problem_type_id=problem_type_id,
        difficulty=difficulty,
        seed=seed,
    )


@dataclass(frozen=True)
class GeneratedQuestion:
    """Một câu hỏi do LLM sinh, đã qua kiểm tra cấu trúc."""

    question: str
    solution: tuple[str, ...]
    answer: str

    def to_payload(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "solution": list(self.solution),
            "answer": self.answer,
        }


def parse_generated_question(item: object) -> GeneratedQuestion | None:
    """Trả ``GeneratedQuestion`` hoặc ``None`` nếu thiếu/sai trường."""
    if not isinstance(item, Mapping):
        return None
    question = item.get("question")
    solution = item.get("solution")
    answer = item.get("answer")
    if not _is_text(question) or not _is_text(answer):
        return None
    if (
        not isinstance(solution, list)
        or not solution
        or not all(_is_text(step) for step in solution)
    ):
        return None
    if normalize_answer(answer) is None:
        return None
    return GeneratedQuestion(
        question=question.strip(),
        solution=tuple(step.strip() for step in solution),
        answer=answer.strip(),
    )


def parse_solve_answer(response: object) -> str | None:
    """Trả đáp án độc lập đã làm sạch hoặc ``None`` nếu phản hồi sai."""
    if not isinstance(response, Mapping):
        return None
    answer = response.get("answer")
    if not _is_text(answer):
        return None
    if normalize_answer(answer) is None:
        return None
    return answer.strip()
