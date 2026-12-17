"""Generate solution methods, inject one error per branch and label it.

The flow follows ``docs/generation_design.md``:

* B1 label the problem type;
* B2–B3 ask the LLM for other methods and drop wrong or duplicate ones;
* B4 pick injectable steps and the errors applicable to the problem type;
* B5 ask the LLM to inject each error and continue on the wrong value;
* B6 label the wrong step and drop branches whose label disagrees;
* B7 assemble ``Branch`` records and drop duplicate paths.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from ..answers import answers_equal
from ..models import Branch, Method, Q
from ..text import normalize_step
from .filters import deduplicate_branches, filter_methods
from .labeler import Labeler
from .llm import LLMClient
from .parsing import Injection, parse_injection, parse_method, response_items
from .prompts import (
    build_injection_prompt,
    build_injection_retry_prompt,
    build_methods_prompt,
)

logger = logging.getLogger(__name__)


class DistractorGenerator:
    """Produce contract ``Branch`` records for one question at a time."""

    def __init__(
        self,
        llm: LLMClient,
        labeler: Labeler,
        error_catalog: Sequence[Mapping[str, Any]],
        *,
        max_methods: int = 2,
        methods_temperature: float = 0.7,
        injection_temperature: float = 0.3,
    ) -> None:
        if max_methods < 0:
            raise ValueError("max_methods must be non-negative")
        self.llm = llm
        self.labeler = labeler
        self.max_methods = max_methods
        self.methods_temperature = methods_temperature
        self.injection_temperature = injection_temperature
        self._errors_by_type: dict[str, list[Mapping[str, Any]]] = {}
        for error in error_catalog:
            for problem_type_id in error["applicable_problem_type_ids"]:
                self._errors_by_type.setdefault(problem_type_id, []).append(error)

    def label_problem_type(self, question: str) -> str:
        return self.labeler.problem_type(question).label_id

    def applicable_errors(self, problem_type_id: str) -> list[Mapping[str, Any]]:
        return list(self._errors_by_type.get(problem_type_id, []))

    def generate_methods(self, q: Q) -> list[Method]:
        sample = q.sample_method
        if self.max_methods == 0:
            return [sample]
        system, user = build_methods_prompt(
            q.question, q.solution, q.answer, self.max_methods
        )
        response = self.llm.complete_json(
            system, user, temperature=self.methods_temperature
        )
        candidates = []
        for item in response_items(response, "methods"):
            parsed = parse_method(item)
            if parsed is None:
                logger.warning("dropped malformed method: %r", item)
            else:
                candidates.append(parsed)
        return filter_methods(sample, candidates, self.max_methods)

    def inject(self, q: Q, method: Method, step_index: int) -> list[Branch]:
        problem_type_id = self._problem_type_id(q)
        errors = self.applicable_errors(problem_type_id)
        if not errors:
            logger.warning("no applicable errors for %s", problem_type_id)
            return []
        errors_by_id = {error["error_id"]: error for error in errors}
        system, user = build_injection_prompt(
            q.question,
            method.steps,
            step_index,
            errors,
            problem_type_id=problem_type_id,
        )
        response = self.llm.complete_json(
            system, user, temperature=self.injection_temperature
        )
        branches = []
        for item in response_items(response, "injections"):
            injection = self._accept(item, method, step_index, errors_by_id)
            if injection is None:
                continue
            if answers_equal(injection.final_answer, q.answer):
                injection = self._retry_same_answer(
                    q, method, step_index, errors_by_id, injection
                )
            branch = self._build_branch(
                q, problem_type_id, method, step_index, injection
            )
            if branch is not None:
                branches.append(branch)
        return branches

    def generate(self, q: Q) -> list[Branch]:
        if q.problem_type_id is None:
            q.label(self)
        methods = q.generate_methods(self)
        branches = []
        for method in methods:
            for step in q.steps(method):
                if step.is_injectable():
                    branches.extend(step.inject_errors(self))
                else:
                    logger.info(
                        "skipped step %d of method %d: restates the question",
                        step.index,
                        method.index,
                    )
        return deduplicate_branches(branches)

    @staticmethod
    def _problem_type_id(q: Q) -> str:
        if q.problem_type_id is None:
            raise ValueError("label the question before injecting errors")
        return q.problem_type_id

    @staticmethod
    def _accept(
        item: object,
        method: Method,
        step_index: int,
        errors_by_id: Mapping[str, Mapping[str, Any]],
    ) -> Injection | None:
        injection = parse_injection(item)
        if injection is None:
            logger.warning("dropped malformed injection: %r", item)
            return None
        if injection.error_id not in errors_by_id:
            logger.warning(
                "dropped injection with non-applicable error %s", injection.error_id
            )
            return None
        if normalize_step(injection.wrong_step) == normalize_step(
            method.steps[step_index]
        ):
            logger.info("dropped injection %s: step unchanged", injection.error_id)
            return None
        return injection

    def _retry_same_answer(
        self,
        q: Q,
        method: Method,
        step_index: int,
        errors_by_id: Mapping[str, Mapping[str, Any]],
        injection: Injection,
    ) -> Injection:
        """Ask once more; keep the original if the retry is unusable."""
        system, user = build_injection_retry_prompt(
            q.question,
            method.steps,
            step_index,
            errors_by_id[injection.error_id],
            injection.as_dict(),
            q.answer,
            problem_type_id=q.problem_type_id,
        )
        response = self.llm.complete_json(
            system, user, temperature=self.injection_temperature
        )
        for item in response_items(response, "injections"):
            retried = self._accept(item, method, step_index, errors_by_id)
            if retried is not None and retried.error_id == injection.error_id:
                return retried
        logger.info("retry for %s gave no usable injection", injection.error_id)
        return injection

    def _build_branch(
        self,
        q: Q,
        problem_type_id: str,
        method: Method,
        step_index: int,
        injection: Injection,
    ) -> Branch | None:
        match = self.labeler.error(
            f"{injection.error_description}. {injection.wrong_step}",
            context=q.question,
            problem_type_id=problem_type_id,
        )
        if match.label_id != injection.error_id:
            logger.info(
                "dropped injection: target %s but labeled %s (similarity %.3f)",
                injection.error_id,
                match.label_id,
                match.similarity,
            )
            return None
        steps = (
            *method.steps[:step_index],
            injection.wrong_step,
            *injection.following_steps,
        )
        return Branch(
            problem_type_id=problem_type_id,
            method_index=method.index,
            step_index=step_index,
            steps=steps,
            correct_step=method.steps[step_index],
            wrong_step=injection.wrong_step,
            final_answer=injection.final_answer,
            error_id=match.label_id,
            similarity=float(match.similarity),
        )
