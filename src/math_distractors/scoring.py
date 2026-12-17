"""Probability-based scoring and ranking for labeled distractors."""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

TOPIC_FIELDS = (
    "dataset_id",
    "problem_type_id",
    "error_id",
    "error_count",
    "wrong_attempt_count",
    "probability",
)
GENERAL_FIELDS = (
    "dataset_id",
    "error_id",
    "error_count",
    "wrong_attempt_count",
    "probability",
)


class StatsDataError(ValueError):
    """Raised when a probability CSV is malformed or internally inconsistent."""


class StatsUnavailableError(LookupError):
    """Raised when the requested dataset or problem-type statistics do not exist."""


@dataclass(frozen=True)
class ProbabilityScores:
    """The two independent probabilities used to score a distractor."""

    score1: float
    score2: float


@dataclass(frozen=True)
class ScoredDistractor[T]:
    """A distractor paired with its error ID and both probability scores."""

    distractor: T
    error_id: str
    score1: float
    score2: float


def _read_probability_csv(path: Path, fields: tuple[str, ...]) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file, strict=True)
            if (
                reader.fieldnames is None
                or len(reader.fieldnames) != len(fields)
                or set(reader.fieldnames) != set(fields)
            ):
                raise StatsDataError(
                    f"{path}: expected CSV columns {', '.join(fields)}"
                )

            rows = []
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise StatsDataError(
                        f"{path}:{reader.line_num}: invalid column count"
                    )
                rows.append({key: value.strip() for key, value in row.items()})
            if not rows:
                raise StatsDataError(f"{path}: CSV contains no data rows")
            return rows
    except (OSError, UnicodeError, csv.Error) as exc:
        raise StatsDataError(f"{path}: cannot read valid CSV: {exc}") from exc


def _parse_count(value: str, context: str) -> int:
    if not re.fullmatch(r"[0-9]+", value):
        raise StatsDataError(
            f"{context}: expected a non-negative integer, got {value!r}"
        )
    return int(value)


def _parse_probability(value: str, count: int, denominator: int, context: str) -> float:
    if denominator == 0:
        if count != 0 or value:
            raise StatsDataError(
                f"{context}: probability must be empty when wrong_attempt_count is zero"
            )
        return 0.0
    try:
        probability = Decimal(value)
    except InvalidOperation as exc:
        raise StatsDataError(f"{context}: invalid probability {value!r}") from exc
    if not probability.is_finite() or not Decimal(0) <= probability <= Decimal(1):
        raise StatsDataError(
            f"{context}: probability must be finite and between 0 and 1"
        )
    expected = Decimal(f"{count / denominator:.6f}")
    if probability != expected:
        raise StatsDataError(
            f"{context}: probability {value!r} does not match "
            f"error_count/wrong_attempt_count ({expected})"
        )
    return float(probability)


def _required_value(row: dict[str, str], field: str, context: str) -> str:
    value = row[field]
    if not value:
        raise StatsDataError(f"{context}: {field} must not be empty")
    return value


def _load_topic_probabilities(
    path: Path,
) -> tuple[dict[tuple[str, str, str], float], set[tuple[str, str]]]:
    rows = _read_probability_csv(path, TOPIC_FIELDS)
    probabilities: dict[tuple[str, str, str], float] = {}
    denominators: dict[tuple[str, str], int] = {}
    for line, row in enumerate(rows, start=2):
        context = f"{path}:{line}"
        dataset_id = _required_value(row, "dataset_id", context)
        problem_type_id = _required_value(row, "problem_type_id", context)
        error_id = _required_value(row, "error_id", context)
        count = _parse_count(row["error_count"], context)
        denominator = _parse_count(row["wrong_attempt_count"], context)
        if count > denominator:
            raise StatsDataError(f"{context}: error_count exceeds wrong_attempt_count")

        group = (dataset_id, problem_type_id)
        if group in denominators and denominators[group] != denominator:
            raise StatsDataError(
                f"{context}: inconsistent wrong_attempt_count for {group}"
            )
        denominators[group] = denominator
        key = (dataset_id, problem_type_id, error_id)
        if key in probabilities:
            raise StatsDataError(f"{context}: duplicate stats row for {key}")
        probabilities[key] = _parse_probability(
            row["probability"], count, denominator, context
        )
    return probabilities, set(denominators)


def _load_general_probabilities(
    path: Path,
) -> tuple[dict[tuple[str, str], float], set[str]]:
    rows = _read_probability_csv(path, GENERAL_FIELDS)
    probabilities: dict[tuple[str, str], float] = {}
    datasets: set[str] = set()
    for line, row in enumerate(rows, start=2):
        context = f"{path}:{line}"
        dataset_id = _required_value(row, "dataset_id", context)
        error_id = _required_value(row, "error_id", context)
        count = _parse_count(row["error_count"], context)
        denominator = _parse_count(row["wrong_attempt_count"], context)
        if count > denominator:
            raise StatsDataError(f"{context}: error_count exceeds wrong_attempt_count")

        datasets.add(dataset_id)
        key = (dataset_id, error_id)
        if key in probabilities:
            raise StatsDataError(f"{context}: duplicate stats row for {key}")
        probabilities[key] = _parse_probability(
            row["probability"], count, denominator, context
        )
    return probabilities, datasets


class ProbabilityScorer:
    """Load generated probability tables once and score labeled distractors.

    Score 1 is keyed by (dataset, problem type, error); score 2 is keyed by
    (dataset, error). Missing error rows score zero only when their statistics
    group exists. Missing groups raise :class:`StatsUnavailableError`.
    """

    def __init__(self, root: Path | None = None) -> None:
        project_root = root or Path(__file__).resolve().parents[2]
        main_data = project_root / "data" / "maindata"
        self._topic_probabilities, self._topic_groups = _load_topic_probabilities(
            main_data / "topic_error_probabilities.csv"
        )
        self._general_probabilities, self._general_datasets = (
            _load_general_probabilities(main_data / "general_error_probabilities.csv")
        )

    def score(
        self, error_id: str, problem_type_id: str, dataset_id: str
    ) -> ProbabilityScores:
        """Return score 1 and score 2 for one labeled distractor."""
        normalized_ids = []
        for value, name in (
            (error_id, "error_id"),
            (problem_type_id, "problem_type_id"),
            (dataset_id, "dataset_id"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
            normalized_ids.append(value.strip())
        error_id, problem_type_id, dataset_id = normalized_ids

        topic_group = (dataset_id, problem_type_id)
        if topic_group not in self._topic_groups:
            raise StatsUnavailableError(
                f"No topic probability stats for dataset {dataset_id!r} "
                f"and problem type {problem_type_id!r}"
            )
        if dataset_id not in self._general_datasets:
            raise StatsUnavailableError(
                f"No general probability stats for dataset {dataset_id!r}"
            )
        return ProbabilityScores(
            score1=self._topic_probabilities.get(
                (dataset_id, problem_type_id, error_id), 0.0
            ),
            score2=self._general_probabilities.get((dataset_id, error_id), 0.0),
        )

    def score_distractors[T](
        self,
        distractors: Iterable[tuple[str, T]],
        problem_type_id: str,
        dataset_id: str,
    ) -> list[ScoredDistractor[T]]:
        """Score ``(error_id, distractor)`` pairs without losing item identity."""
        scored: list[ScoredDistractor[T]] = []
        for error_id, distractor in distractors:
            scores = self.score(error_id, problem_type_id, dataset_id)
            scored.append(
                ScoredDistractor(
                    distractor=distractor,
                    error_id=error_id,
                    score1=scores.score1,
                    score2=scores.score2,
                )
            )
        return scored


def rank_distractors[T](
    distractors: Iterable[ScoredDistractor[T]],
) -> list[ScoredDistractor[T]]:
    """Rank by score 1 descending, then score 2 descending; ties stay stable."""
    return sorted(
        distractors, key=lambda item: (item.score1, item.score2), reverse=True
    )


def score_and_rank_distractors[T](
    distractors: Iterable[tuple[str, T]],
    problem_type_id: str,
    dataset_id: str,
    scorer: ProbabilityScorer | None = None,
) -> list[ScoredDistractor[T]]:
    """Score and rank ``(error_id, distractor)`` pairs in one call."""
    selected_scorer = scorer if scorer is not None else ProbabilityScorer()
    return rank_distractors(
        selected_scorer.score_distractors(
            distractors, problem_type_id=problem_type_id, dataset_id=dataset_id
        )
    )
