"""Bản giả lập cho generator và scorer để test CLI không cần mạng/model."""

from __future__ import annotations

import json
from pathlib import Path

from math_distractors.labeling import LabelMatch
from math_distractors.models import Branch
from math_distractors.question_generation import GenerationOutcome
from math_distractors.question_generation.levels import load_level_catalog
from math_distractors.scoring import ScoredDistractor

QUESTION = "Giải phương trình 2x + 3 = 11."
SOLUTION = ["2x + 3 = 11", "2x = 11 - 3", "2x = 8", "x = 4"]
ANSWER = "4"
PROBLEM_TYPE = "GIAIPHUONGTRINHDANGAXB0"
ERROR_ID = "CHUYENVEKHONGDOIDAU"
OTHER_ERROR_ID = "SAIQUYTACDAU"

DEFAULT_STEPS = ("2x + 3 = 11", "2x = 11 + 3", "2x = 14", "x = 7")


def make_branch(
    final_answer: str = "7",
    *,
    error_id: str = ERROR_ID,
    problem_type_id: str = PROBLEM_TYPE,
    method_index: int = 0,
    step_index: int = 1,
    wrong_step: str = "2x = 11 + 3",
    steps: tuple[str, ...] = DEFAULT_STEPS,
) -> Branch:
    return Branch(
        problem_type_id=problem_type_id,
        method_index=method_index,
        step_index=step_index,
        steps=steps,
        correct_step="2x = 11 - 3",
        wrong_step=wrong_step,
        final_answer=final_answer,
        error_id=error_id,
    )


class FakeGenerator:
    """Trả về sẵn danh sách ``Branch``; không gọi LLM hay model."""

    def __init__(self, branches, problem_type: str = PROBLEM_TYPE):
        self.branches = list(branches)
        self.problem_type = problem_type
        self.label_calls = []
        self.seen = []

    def generate(self, q):
        self.seen.append(q)
        return list(self.branches)

    def label_problem_type(self, question):
        self.label_calls.append(question)
        return self.problem_type


class FakeScorer:
    """Chấm điểm cố định theo ``error_id``."""

    def __init__(self, scores: dict[str, tuple[float, float]] | None = None):
        self.scores = scores or {}
        self.calls = []

    def score_distractors(self, distractors, problem_type_id, dataset_id):
        self.calls.append((problem_type_id, dataset_id))
        result = []
        for error_id, distractor in distractors:
            score1, score2 = self.scores.get(error_id, (0.0, 0.0))
            result.append(
                ScoredDistractor(
                    distractor=distractor,
                    error_id=error_id,
                    score1=score1,
                    score2=score2,
                )
            )
        return result


SMALL_LEVEL_8_TOPIC = "TOPIC_8"
SMALL_LEVEL_9_TOPIC = "TOPIC_9"
SMALL_ERROR_ID = "E_ONE"


def write_small_catalog(root: Path) -> None:
    """Ghi danh mục dạng bài, bảng lớp và lỗi nhỏ vào ``root``."""
    labels = root / "data" / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    problem_types = [
        {
            "problem_type_id": "PT_ALPHA",
            "topic_id": SMALL_LEVEL_8_TOPIC,
            "topic": "Chủ đề 8",
            "name": "Dạng A",
            "description": "Dạng A",
            "examples": ["Ví dụ A1.", "Ví dụ A2."],
        },
        {
            "problem_type_id": "PT_BETA",
            "topic_id": SMALL_LEVEL_8_TOPIC,
            "topic": "Chủ đề 8",
            "name": "Dạng B",
            "description": "Dạng B",
            "examples": ["Ví dụ B1."],
        },
        {
            "problem_type_id": "PT_GAMMA",
            "topic_id": SMALL_LEVEL_9_TOPIC,
            "topic": "Chủ đề 9",
            "name": "Dạng C",
            "description": "Dạng C",
            "examples": ["Ví dụ C1."],
        },
    ]
    levels = {
        "version": 1,
        "topic_grades": {
            SMALL_LEVEL_8_TOPIC: [8, 9],
            SMALL_LEVEL_9_TOPIC: [9],
        },
        "problem_type_grades": {},
    }
    errors = [
        {
            "error_id": SMALL_ERROR_ID,
            "name": "Lỗi thử",
            "description": "Lỗi thử",
            "applicable_problem_type_ids": [
                "PT_ALPHA",
                "PT_BETA",
                "PT_GAMMA",
            ],
            "examples": [],
        }
    ]
    (labels / "problem_types.json").write_text(
        json.dumps(problem_types, ensure_ascii=False), encoding="utf-8"
    )
    (labels / "levels.json").write_text(
        json.dumps(levels, ensure_ascii=False), encoding="utf-8"
    )
    (labels / "errors_labels.json").write_text(
        json.dumps(errors, ensure_ascii=False), encoding="utf-8"
    )


def small_levels(root: Path):
    write_small_catalog(root)
    problem_types = json.loads(
        (root / "data" / "labels" / "problem_types.json").read_text(encoding="utf-8")
    )
    return problem_types, load_level_catalog(root, problem_types)


class FakeCandidateLabeler:
    """Trả danh sách ``LabelMatch`` cấu hình sẵn cho top-k dạng bài."""

    def __init__(self, candidates=None):
        self.candidates = candidates
        self.calls = []

    def problem_type_candidates(self, question, *, k=3):
        self.calls.append((question, k))
        if callable(self.candidates):
            found = list(self.candidates(question))
        else:
            found = list(self.candidates or [])
        return found[:k]


class FakeQuestionLLM:
    """Trả lần lượt các phản hồi JSON đã xếp hàng và ghi lại mọi lần gọi."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete_json(self, system, user, *, temperature):
        self.calls.append({"system": system, "user": user, "temperature": temperature})
        if not self.responses:
            raise AssertionError("unexpected LLM call")
        response = self.responses.pop(0)
        return response(user) if callable(response) else response


class FakeQuestionGenerator:
    """Bộ sinh câu hỏi giả trả sẵn ``GenerationOutcome`` hoặc ném lỗi."""

    def __init__(self, outcome=None, error=None):
        self.outcome = outcome or GenerationOutcome(accepted=[], failed=[])
        self.error = error
        self.calls = []

    def generate(self, request):
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return self.outcome


def generated_response(
    question="Đề mới cho dạng A.", solution=("Bước 1.", "Bước 2."), answer="4"
):
    return {
        "questions": [
            {
                "question": question,
                "solution": list(solution),
                "answer": answer,
            }
        ]
    }


def solve_response(answer="4"):
    return {"answer": answer}


def label_matches(*label_ids):
    return [
        LabelMatch(label_id, 1.0 - index * 0.1)
        for index, label_id in enumerate(label_ids)
    ]
