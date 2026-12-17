"""Normalize solution steps so that equivalent spellings compare equal."""

from __future__ import annotations

import re
from collections.abc import Sequence

_SYMBOLS = str.maketrans(
    {
        "−": "-",
        "–": "-",
        "×": "*",
        "·": "*",
        "∙": "*",
        "÷": "/",
        ":": "/",
    }
)
_DECIMAL_COMMA = re.compile(r"(?<=\d),(?=\d)")
_WHITESPACE = re.compile(r"\s+")
_OPERATORS = frozenset("=+-*/^<>≤≥")


def normalize_step(step: str) -> str:
    """Lower-case, drop whitespace and unify operators and decimal commas."""
    text = step.casefold().translate(_SYMBOLS)
    text = _DECIMAL_COMMA.sub(".", text)
    return _WHITESPACE.sub("", text)


def normalize_steps(steps: Sequence[str]) -> tuple[str, ...]:
    return tuple(normalize_step(step) for step in steps)


def normalize_label(text: str) -> str:
    """Normalize free text such as a strategy name."""
    return _WHITESPACE.sub(" ", text.casefold()).strip()


def is_subsequence(short: Sequence[str], long: Sequence[str]) -> bool:
    """Return whether ``short`` appears in ``long`` in order, gaps allowed."""
    remaining = iter(long)
    return all(item in remaining for item in short)


def is_restatement(step: str, question: str) -> bool:
    """Return whether a step only copies an expression from the question.

    A step counts as a restatement when it contains an operator and its
    normalized text appears verbatim in the normalized question. Bare values
    such as ``4`` never count, since they may be a genuine result.
    """
    normalized = normalize_step(step)
    if not normalized or not _OPERATORS.intersection(normalized):
        return False
    return normalized in normalize_step(question)
