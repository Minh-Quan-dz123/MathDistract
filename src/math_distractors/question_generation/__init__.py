"""Sinh câu hỏi mới theo lớp bằng LLM rồi chạy luồng sinh đáp án nhiễu.

Các tên chính: ``QuestionGenerator``, ``Request``, ``GeneratedQuestion``,
``parse_request``, ``build_question_generator``, ``generate_questions``.
"""

from .generator import (
    FailedItem,
    GeneratedItem,
    GenerationOutcome,
    QuestionGenerator,
    Request,
    TypeCandidateLabeler,
)
from .levels import (
    LevelCatalog,
    load_level_catalog,
    load_problem_types,
)
from .parsing import GeneratedQuestion, parse_request
from .pipeline import (
    build_question_generator,
    generate_questions,
    rank_distractor_branches,
)

__all__ = [
    "FailedItem",
    "GeneratedItem",
    "GeneratedQuestion",
    "GenerationOutcome",
    "LevelCatalog",
    "QuestionGenerator",
    "Request",
    "TypeCandidateLabeler",
    "build_question_generator",
    "generate_questions",
    "load_level_catalog",
    "load_problem_types",
    "parse_request",
    "rank_distractor_branches",
]
