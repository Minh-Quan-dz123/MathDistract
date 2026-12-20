"""Sinh câu hỏi theo lớp và kiểm tra bằng các bước G1–G4."""

from __future__ import annotations

import logging
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from ..answers import answers_equal
from ..call_api_and_prompt.parsing import response_items
from ..text import normalize_step
from .levels import LevelCatalog
from .parsing import (
    DIFFICULTIES,
    MAX_COUNT,
    MIN_COUNT,
    Request,
    parse_generated_question,
    parse_solve_answer,
)
from .prompts import build_question_prompt, build_solve_prompt

if TYPE_CHECKING:
    from ..call_api_and_prompt.llm import LLMClient
    from ..labeling import LabelMatch

logger = logging.getLogger(__name__)

REASON_UNPARSEABLE = "KHONG_PARSE_DUOC"
REASON_DUPLICATE = "TRUNG_CAU_HOI"
REASON_ANSWER_MISMATCH = "DAP_AN_KHONG_NHAT_QUAN"
REASON_WRONG_TYPE = "SAI_DANG_BAI"


class TypeCandidateLabeler(Protocol):
    def problem_type_candidates(
        self, question: str, *, k: int = 3
    ) -> list[LabelMatch]: ...


@dataclass(frozen=True)
class GeneratedItem:
    """Một câu hỏi được nhận sau khi qua G1–G4."""

    question: str
    solution: tuple[str, ...]
    answer: str
    problem_type_id: str
    topic_id: str
    level: int
    difficulty: str
    type_rank: int
    attempts: int

    @property
    def verification(self) -> dict[str, Any]:
        return {
            "answer_check": "passed",
            "type_rank": self.type_rank,
            "attempts": self.attempts,
        }


@dataclass(frozen=True)
class FailedItem:
    problem_type_id: str
    reason: str
    attempts: int


@dataclass(frozen=True)
class GenerationOutcome:
    accepted: list[GeneratedItem]
    failed: list[FailedItem]


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class QuestionGenerator:
    """Sinh và kiểm tra câu hỏi mới cho từng dạng bài đích."""

    def __init__(
        self,
        llm: LLMClient,
        labeler: TypeCandidateLabeler,
        problem_types: Sequence[Mapping[str, Any]],
        levels: LevelCatalog,
        *,
        max_attempts: int = 3,
        top_k: int = 3,
        temperature: float = 0.9,
        solve_temperature: float = 0.0,
        example_limit: int = 3,
    ) -> None:
        if not _is_int(max_attempts) or max_attempts < 1:
            raise ValueError("max_attempts phải là số nguyên dương")
        if not _is_int(top_k) or top_k < 1:
            raise ValueError("top_k phải là số nguyên dương")
        if not _is_int(example_limit) or example_limit < 0:
            raise ValueError("example_limit phải là số nguyên không âm")
        self.llm = llm
        self.labeler = labeler
        self.problem_types = tuple(problem_types)
        self.levels = levels
        self.max_attempts = max_attempts
        self.top_k = top_k
        self.temperature = temperature
        self.solve_temperature = solve_temperature
        self.example_limit = example_limit
        self._records: dict[str, Mapping[str, Any]] = {}
        example_signatures: set[str] = set()
        for record in self.problem_types:
            problem_type_id = record.get("problem_type_id")
            if isinstance(problem_type_id, str):
                self._records[problem_type_id] = record
            examples = record.get("examples", [])
            if isinstance(examples, list):
                for example in examples:
                    if isinstance(example, str) and example.strip():
                        example_signatures.add(normalize_step(example))
        self._example_signatures = frozenset(example_signatures)

    def generate(self, request: Request) -> GenerationOutcome:
        """Chạy vòng lặp sinh ``request.count`` câu theo yêu cầu."""
        self._validate_request(request)
        pool = self.levels.eligible_problem_types(
            request.level,
            topic_id=request.topic_id,
            problem_type_id=request.problem_type_id,
        )
        rng = random.Random(request.seed)
        bag: list[str] = []
        seen_questions: set[str] = set()
        accepted: list[GeneratedItem] = []
        failed: list[FailedItem] = []
        for _ in range(request.count):
            if not bag:
                bag = list(pool)
                rng.shuffle(bag)
            target_id = bag.pop()
            record = self._record_for(target_id)
            item = None
            last_reason = REASON_UNPARSEABLE
            for attempt in range(1, self.max_attempts + 1):
                item, reason = self._try_generate(
                    target_id,
                    record,
                    request,
                    seen_questions,
                    attempt,
                )
                if item is not None:
                    break
                last_reason = reason or last_reason
                logger.info(
                    "bỏ lần thử %d/%d cho %s: %s",
                    attempt,
                    self.max_attempts,
                    target_id,
                    last_reason,
                )
            if item is None:
                logger.warning(
                    "không sinh được câu cho %s sau %d lần thử: %s",
                    target_id,
                    self.max_attempts,
                    last_reason,
                )
                failed.append(FailedItem(target_id, last_reason, self.max_attempts))
                continue
            seen_questions.add(normalize_step(item.question))
            accepted.append(item)
        return GenerationOutcome(accepted=accepted, failed=failed)

    def _validate_request(self, request: Request) -> None:
        if not _is_int(request.count) or not MIN_COUNT <= request.count <= MAX_COUNT:
            raise ValueError("count phải nằm trong khoảng 1-20")
        if request.difficulty not in DIFFICULTIES:
            raise ValueError("difficulty phải là một trong: " + ", ".join(DIFFICULTIES))
        if request.seed is not None and not _is_int(request.seed):
            raise ValueError("seed phải là số nguyên")

    def _record_for(self, problem_type_id: str) -> Mapping[str, Any]:
        record = self._records.get(problem_type_id)
        if record is None:
            raise ValueError(f"không có dạng bài: {problem_type_id!r}")
        return record

    def _try_generate(
        self,
        target_id: str,
        record: Mapping[str, Any],
        request: Request,
        seen_questions: set[str],
        attempt: int,
    ) -> tuple[GeneratedItem | None, str | None]:
        # G1: sinh câu hỏi.
        system, user = build_question_prompt(
            record,
            level=request.level,
            difficulty=request.difficulty,
            example_limit=self.example_limit,
        )
        response = self.llm.complete_json(system, user, temperature=self.temperature)
        items = response_items(response, "questions")
        if not items:
            return None, REASON_UNPARSEABLE
        parsed = parse_generated_question(items[0])
        if parsed is None:
            return None, REASON_UNPARSEABLE

        # G2: trùng câu hỏi.
        signature = normalize_step(parsed.question)
        if signature in self._example_signatures or signature in seen_questions:
            return None, REASON_DUPLICATE

        # G3: kiểm tra đáp án bằng lần giải độc lập.
        solve_system, solve_user = build_solve_prompt(parsed.question)
        solve_response = self.llm.complete_json(
            solve_system, solve_user, temperature=self.solve_temperature
        )
        independent_answer = parse_solve_answer(solve_response)
        if independent_answer is None or not answers_equal(
            parsed.answer, independent_answer
        ):
            return None, REASON_ANSWER_MISMATCH

        # G4: dạng bài đích phải nằm trong top-k của bộ gán nhãn.
        matches = self.labeler.problem_type_candidates(parsed.question, k=self.top_k)
        type_rank = None
        for position, match in enumerate(matches, start=1):
            if getattr(match, "label_id", None) == target_id:
                type_rank = position
                break
        if type_rank is None or type_rank > self.top_k:
            return None, REASON_WRONG_TYPE

        topic_id = record.get("topic_id")
        if not isinstance(topic_id, str) or not topic_id:
            topic_id = self.levels.topic_by_problem_type.get(target_id, "")
        return (
            GeneratedItem(
                question=parsed.question,
                solution=parsed.solution,
                answer=parsed.answer,
                problem_type_id=target_id,
                topic_id=topic_id,
                level=request.level,
                difficulty=request.difficulty,
                type_rank=type_rank,
                attempts=attempt,
            ),
            None,
        )
