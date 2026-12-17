"""Validate the JSON items returned by the LLM."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..answers import normalize_answer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Injection:
    """One validated item of an injection response."""

    error_id: str
    error_description: str
    wrong_step: str
    following_steps: tuple[str, ...]
    final_answer: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "error_id": self.error_id,
            "error_description": self.error_description,
            "wrong_step": self.wrong_step,
            "following_steps": list(self.following_steps),
            "final_answer": self.final_answer,
        }


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def response_items(response: Mapping[str, Any], key: str) -> list[Any]:
    """Return ``response[key]`` when it is a list, otherwise an empty list."""
    items = response.get(key)
    if not isinstance(items, list):
        logger.warning("LLM response has no %r list; treated as empty", key)
        return []
    return items


def parse_method(item: object) -> tuple[str, tuple[str, ...], str] | None:
    """Return ``(strategy, steps, final_answer)`` or None if malformed."""
    if not isinstance(item, Mapping):
        return None
    strategy = item.get("strategy")
    steps = item.get("steps")
    final_answer = item.get("final_answer")
    if not (
        _is_text(strategy)
        and isinstance(steps, list)
        and steps
        and all(_is_text(step) for step in steps)
        and _is_text(final_answer)
    ):
        return None
    return (
        strategy.strip(),
        tuple(step.strip() for step in steps),
        final_answer.strip(),
    )


def parse_injection(item: object) -> Injection | None:
    """Return a validated ``Injection`` or None if malformed."""
    if not isinstance(item, Mapping):
        return None
    following = item.get("following_steps", [])
    fields = (
        item.get("error_id"),
        item.get("error_description"),
        item.get("wrong_step"),
        item.get("final_answer"),
    )
    if not all(_is_text(value) for value in fields):
        return None
    if not isinstance(following, list) or not all(_is_text(step) for step in following):
        return None
    error_id, description, wrong_step, final_answer = (
        value.strip() for value in fields
    )
    if normalize_answer(final_answer) is None:
        return None
    return Injection(
        error_id=error_id,
        error_description=description,
        wrong_step=wrong_step,
        following_steps=tuple(step.strip() for step in following),
        final_answer=final_answer,
    )
