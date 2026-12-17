"""Core data structures of the generation side.

``Q`` is one question with its sample solution ``S0`` and answer ``A0``.
``Method`` is one correct solution path. ``S`` is one step of a path and can
have errors injected into it. ``Branch`` is one wrong answer with exactly one
injected error, in the shape fixed by ``docs/data_contract.md``.

Scoring and ranking of wrong answers belong to the result-processing side
(``scoring.ScoredDistractor``), so there is no answer class here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .text import is_restatement

if TYPE_CHECKING:
    from .call_api_and_prompt.generate import DistractorGenerator

CONTRACT_VERSION = 1
DEFAULT_DATASET_ID = "THCS_X_GIALAP"
SAMPLE_STRATEGY = "Lời giải mẫu"


@dataclass(frozen=True)
class Method:
    """One correct solution path; ``index`` 0 is the sample solution S0."""

    index: int
    strategy: str
    steps: tuple[str, ...]
    final_answer: str

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("method index must be non-negative")
        if not self.steps:
            raise ValueError("a method needs at least one step")
        object.__setattr__(self, "steps", tuple(self.steps))


@dataclass(frozen=True)
class Branch:
    """One wrong solution path: exactly one injected error, no cascading."""

    problem_type_id: str
    method_index: int
    step_index: int
    steps: tuple[str, ...]
    correct_step: str
    wrong_step: str
    final_answer: str
    error_id: str
    similarity: float | None = None
    contract_version: int = CONTRACT_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "steps", tuple(self.steps))
        if not 0 <= self.step_index < len(self.steps):
            raise ValueError("step_index must point into steps")
        if self.steps[self.step_index] != self.wrong_step:
            raise ValueError("wrong_step must appear in steps at step_index")

    def to_dict(self) -> dict[str, Any]:
        """Return the record in the field order of the data contract."""
        record: dict[str, Any] = {
            "contract_version": self.contract_version,
            "problem_type_id": self.problem_type_id,
            "method_index": self.method_index,
            "step_index": self.step_index,
            "steps": list(self.steps),
            "correct_step": self.correct_step,
            "wrong_step": self.wrong_step,
            "final_answer": self.final_answer,
            "error_id": self.error_id,
        }
        if self.similarity is not None:
            record["similarity"] = self.similarity
        return record


@dataclass
class S:
    """One step of a correct solution path."""

    q: Q
    method: Method
    index: int

    @property
    def content(self) -> str:
        return self.method.steps[self.index]

    def is_injectable(self) -> bool:
        """Return False for a step that only restates the question."""
        return not is_restatement(self.content, self.q.question)

    def inject_errors(self, generator: DistractorGenerator) -> list[Branch]:
        """Inject each applicable error into this step (B5–B7)."""
        return generator.inject(self.q, self.method, self.index)


@dataclass
class Q:
    """A question with its sample solution S0 and answer A0."""

    question: str
    solution: list[str]
    answer: str
    dataset_id: str = DEFAULT_DATASET_ID
    problem_type_id: str | None = None
    methods: list[Method] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("question must be a non-empty string")
        if (
            not isinstance(self.solution, list)
            or not self.solution
            or not all(isinstance(step, str) and step.strip() for step in self.solution)
        ):
            raise ValueError("solution must be a non-empty list of steps")
        if not isinstance(self.answer, str) or not self.answer.strip():
            raise ValueError("answer must be a non-empty string")
        if not isinstance(self.dataset_id, str) or not self.dataset_id.strip():
            raise ValueError("dataset_id must be a non-empty string")

    @property
    def sample_method(self) -> Method:
        return Method(0, SAMPLE_STRATEGY, tuple(self.solution), self.answer)

    def label(self, generator: DistractorGenerator) -> str:
        """Assign and return the problem-type ID (B1)."""
        self.problem_type_id = generator.label_problem_type(self.question)
        return self.problem_type_id

    def generate_methods(self, generator: DistractorGenerator) -> list[Method]:
        """Build the list of distinct correct solution paths (B2–B3)."""
        self.methods = generator.generate_methods(self)
        return self.methods

    def steps(self, method: Method) -> list[S]:
        return [S(self, method, index) for index in range(len(method.steps))]

    def generate_branches(self, generator: DistractorGenerator) -> list[Branch]:
        """Run the full generation flow and return the wrong branches."""
        return generator.generate(self)
