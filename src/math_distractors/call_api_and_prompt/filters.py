"""Drop duplicate or wrong solution methods and duplicate branches."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence

from ..answers import answers_equal
from ..models import Branch, Method
from ..text import is_subsequence, normalize_label, normalize_steps

logger = logging.getLogger(__name__)


def filter_methods(
    sample: Method,
    candidates: Iterable[tuple[str, Sequence[str], str]],
    max_methods: int,
) -> list[Method]:
    """Keep S0 plus at most ``max_methods`` distinct, correct candidates.

    A candidate is dropped when its answer differs from S0, when its
    normalized steps are a subsequence of a kept method or the other way round
    (merged or split steps), or when its strategy repeats a kept strategy.
    """
    kept = [sample]
    kept_steps = [normalize_steps(sample.steps)]
    kept_strategies: set[str] = set()
    for strategy, steps, final_answer in candidates:
        if len(kept) > max_methods:
            break
        reason = None
        normalized = normalize_steps(steps)
        strategy_key = normalize_label(strategy)
        if not answers_equal(final_answer, sample.final_answer):
            reason = "answer differs from A0"
        elif any(
            is_subsequence(normalized, other) or is_subsequence(other, normalized)
            for other in kept_steps
        ):
            reason = "steps merge or split a kept method"
        elif strategy_key in kept_strategies:
            reason = "strategy repeats a kept method"
        if reason:
            logger.info("dropped method %r: %s", strategy, reason)
            continue
        kept.append(Method(len(kept), strategy, tuple(steps), final_answer))
        kept_steps.append(normalized)
        kept_strategies.add(strategy_key)
    return kept


def deduplicate_branches(branches: Iterable[Branch]) -> list[Branch]:
    """Drop branches with the same method and normalized steps; keep the first."""
    seen: set[tuple[int, tuple[str, ...]]] = set()
    unique = []
    for branch in branches:
        key = (branch.method_index, normalize_steps(branch.steps))
        if key in seen:
            logger.info(
                "dropped duplicate branch at method %d step %d (%s)",
                branch.method_index,
                branch.step_index,
                branch.error_id,
            )
            continue
        seen.add(key)
        unique.append(branch)
    return unique
