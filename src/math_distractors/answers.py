"""Normalize and compare final answers (section 5 of docs/data_contract.md).

Both the generation side and the result-processing side import these helpers
so that ``45``, ``45.0``, ``45,0`` and ``1/2`` versus ``0.5`` are compared the
same way everywhere.
"""

from __future__ import annotations

import re
from fractions import Fraction

_WHITESPACE = re.compile(r"\s+")
_MINUS_SIGNS = str.maketrans({"−": "-", "–": "-"})


def normalize_answer(answer: str) -> Fraction | str | None:
    """Return a rational value, a normalized string, or ``None`` if empty.

    Rules, in order: collapse whitespace; turn a Vietnamese decimal comma into
    a dot when the text has no other dot; read the text as a rational number;
    otherwise fall back to the case-folded string.
    """
    if not isinstance(answer, str):
        raise TypeError("answer must be a string")
    text = _WHITESPACE.sub(" ", answer).strip()
    if not text:
        return None
    compact = text.replace(" ", "").translate(_MINUS_SIGNS)
    if "," in compact and "." not in compact:
        compact = compact.replace(",", ".")
    try:
        return Fraction(compact)
    except (ValueError, ZeroDivisionError):
        return text.casefold()


def answers_equal(first: str, second: str) -> bool:
    """Return whether two answers are equal after normalization.

    Empty answers are never equal to anything, including each other.
    """
    left = normalize_answer(first)
    right = normalize_answer(second)
    if left is None or right is None:
        return False
    return left == right
