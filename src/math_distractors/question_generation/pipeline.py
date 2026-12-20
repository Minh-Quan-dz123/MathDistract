"""Ghép bộ sinh câu hỏi với luồng sinh đáp án nhiễu hiện có."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..call_api_and_prompt.catalog import REPOSITORY_ROOT
from ..models import CONTRACT_VERSION, Q
from ..scoring import score_and_rank_distractors
from ..validation import validate_branches
from .generator import QuestionGenerator
from .levels import load_level_catalog, load_problem_types
from .parsing import parse_request


def build_question_generator(
    root: Path = REPOSITORY_ROOT, *, llm: Any, labeler: Any, **kwargs: Any
) -> QuestionGenerator:
    """Đọc danh mục và ``levels.json`` rồi tạo ``QuestionGenerator``."""
    problem_types = load_problem_types(root)
    levels = load_level_catalog(root, problem_types)
    return QuestionGenerator(
        llm=llm,
        labeler=labeler,
        problem_types=problem_types,
        levels=levels,
        **kwargs,
    )


def rank_distractor_branches(
    q: Q,
    branches: Sequence[Mapping[str, Any]],
    *,
    generator: Any,
    scorer: Any,
    root: Path = REPOSITORY_ROOT,
) -> dict[str, Any]:
    """Dùng chung cho ``--input`` và ``generate``: lọc, chấm điểm, xếp hạng."""
    if branches:
        first_type = (
            branches[0].get("problem_type_id")
            if isinstance(branches[0], Mapping)
            else None
        )
        problem_type_id = (
            first_type if isinstance(first_type, str) and first_type.strip() else ""
        )
    else:
        problem_type_id = generator.label_problem_type(q.question)
    result = validate_branches(
        branches,
        correct_answer=q.answer,
        problem_type_id=problem_type_id,
        root=root,
    )
    ranked = score_and_rank_distractors(
        [(branch["error_id"], branch) for branch in result.accepted],
        problem_type_id=result.problem_type_id,
        dataset_id=q.dataset_id,
        scorer=scorer,
    )
    return {
        "problem_type_id": result.problem_type_id,
        "dataset_id": q.dataset_id,
        "ranked": [
            {
                "rank": index,
                "final_answer": scored.distractor["final_answer"],
                "error_id": scored.error_id,
                "score1": scored.score1,
                "score2": scored.score2,
                "correct_step": scored.distractor["correct_step"],
                "wrong_step": scored.distractor["wrong_step"],
                "steps": scored.distractor["steps"],
                "method_index": scored.distractor["method_index"],
                "step_index": scored.distractor["step_index"],
            }
            for index, scored in enumerate(ranked, start=1)
        ],
        "rejected": result.rejected,
    }


def _branch_record(branch: Any) -> Mapping[str, Any]:
    if hasattr(branch, "to_dict"):
        return branch.to_dict()
    return branch


def generate_questions(
    payload: Mapping[str, Any],
    *,
    question_generator: Any,
    generator: Any,
    scorer: Any,
    root: Path = REPOSITORY_ROOT,
) -> dict[str, Any]:
    """Sinh câu hỏi theo yêu cầu rồi chạy luồng đáp án nhiễu cho từng câu."""
    request = parse_request(payload)
    outcome = question_generator.generate(request)
    questions: list[dict[str, Any]] = []
    for item in outcome.accepted:
        q = Q(
            question=item.question,
            solution=list(item.solution),
            answer=item.answer,
            problem_type_id=item.problem_type_id,
        )
        branches = [_branch_record(branch) for branch in generator.generate(q)]
        distractor = rank_distractor_branches(
            q,
            branches,
            generator=generator,
            scorer=scorer,
            root=root,
        )
        questions.append(
            {
                "question": item.question,
                "solution": list(item.solution),
                "answer": item.answer,
                "problem_type_id": item.problem_type_id,
                "topic_id": item.topic_id,
                "level": item.level,
                "difficulty": item.difficulty,
                "data_source": "simulated",
                "verification": item.verification,
                "ranked": distractor["ranked"],
                "rejected": distractor["rejected"],
            }
        )
    failed = [
        {
            "problem_type_id": item.problem_type_id,
            "reason": item.reason,
            "attempts": item.attempts,
        }
        for item in outcome.failed
    ]
    return {
        "contract_version": CONTRACT_VERSION,
        "mode": "generate",
        "level": request.level,
        "difficulty": request.difficulty,
        "questions": questions,
        "failed": failed,
    }
