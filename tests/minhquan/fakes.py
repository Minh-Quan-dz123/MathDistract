"""Bản giả lập cho generator và scorer để test CLI không cần mạng/model."""

from __future__ import annotations

from math_distractors.models import Branch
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

    def generate(self, q):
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
