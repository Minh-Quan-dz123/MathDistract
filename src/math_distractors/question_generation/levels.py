"""Bảng lớp theo chủ đề và lọc dạng bài theo lớp.

``data/labels/levels.json`` tách khỏi ``problem_types.json`` để danh mục dạng
bài và artifact embedding không đổi.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..call_api_and_prompt.catalog import REPOSITORY_ROOT

PROBLEM_TYPES_PATH = Path("data") / "labels" / "problem_types.json"
LEVELS_PATH = Path("data") / "labels" / "levels.json"
VALID_GRADES = frozenset({5, 6, 7, 8, 9})


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def load_problem_types(root: Path = REPOSITORY_ROOT) -> list[dict[str, Any]]:
    """Đọc ``problem_types.json`` và kiểm tra các trường cần dùng."""
    path = root / PROBLEM_TYPES_PATH
    try:
        catalog = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: không đọc được danh mục dạng bài: {exc}") from exc
    if not isinstance(catalog, list) or not catalog:
        raise ValueError(f"{path}: cần danh sách dạng bài không rỗng")
    seen: set[str] = set()
    for position, record in enumerate(catalog):
        if not isinstance(record, Mapping):
            raise ValueError(f"{path}[{position}]: bản ghi phải là đối tượng")
        problem_type_id = record.get("problem_type_id")
        topic_id = record.get("topic_id")
        if not (
            isinstance(problem_type_id, str)
            and problem_type_id
            and isinstance(topic_id, str)
            and topic_id
        ):
            raise ValueError(f"{path}[{position}]: thiếu problem_type_id hoặc topic_id")
        if problem_type_id in seen:
            raise ValueError(f"{path}: problem_type_id trùng: {problem_type_id}")
        seen.add(problem_type_id)
    return catalog


def _parse_grades(value: object, where: str) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{where}: cần danh sách lớp")
    grades: list[int] = []
    for item in value:
        if not _is_int(item):
            raise ValueError(f"{where}: lớp phải là số nguyên")
        if item not in VALID_GRADES:
            raise ValueError(f"{where}: lớp {item} ngoài phạm vi 5-9")
        grades.append(item)
    if grades != sorted(set(grades)):
        raise ValueError(f"{where}: danh sách lớp phải tăng dần và không trùng")
    return tuple(grades)


@dataclass(frozen=True)
class LevelCatalog:
    """Tập lớp hợp lệ của từng dạng bài và chủ đề."""

    problem_type_ids: tuple[str, ...]
    grades_by_problem_type: Mapping[str, frozenset[int]]
    topic_by_problem_type: Mapping[str, str]
    topic_grades: Mapping[str, tuple[int, ...]]
    problem_types_by_grade: Mapping[int, tuple[str, ...]]
    problem_types: tuple[Mapping[str, Any], ...] = ()

    def record_for(self, problem_type_id: str) -> Mapping[str, Any]:
        for record in self.problem_types:
            if record.get("problem_type_id") == problem_type_id:
                return record
        raise ValueError(f"không có dạng bài: {problem_type_id!r}")

    def eligible_problem_types(
        self,
        level: int,
        *,
        topic_id: str | None = None,
        problem_type_id: str | None = None,
    ) -> list[str]:
        """Trả danh sách dạng bài hợp lệ theo thứ tự danh mục."""
        if not _is_int(level):
            raise ValueError("level phải là số nguyên")
        if level not in VALID_GRADES:
            raise ValueError("level phải nằm trong khoảng 5-9")
        if topic_id is not None and (
            not isinstance(topic_id, str) or topic_id not in self.topic_grades
        ):
            raise ValueError(f"không có chủ đề: {topic_id!r}")
        if problem_type_id is not None and (
            not isinstance(problem_type_id, str)
            or problem_type_id not in self.grades_by_problem_type
        ):
            raise ValueError(f"không có dạng bài: {problem_type_id!r}")
        if topic_id is not None and problem_type_id is not None:
            if self.topic_by_problem_type[problem_type_id] != topic_id:
                raise ValueError(
                    f"dạng bài {problem_type_id} không thuộc chủ đề {topic_id}"
                )
        if problem_type_id is not None:
            if level not in self.grades_by_problem_type[problem_type_id]:
                raise ValueError(
                    f"dạng bài {problem_type_id} không áp dụng cho lớp {level}"
                )
            return [problem_type_id]
        if topic_id is not None:
            if level not in self.topic_grades[topic_id]:
                raise ValueError(f"chủ đề {topic_id} không áp dụng cho lớp {level}")
            eligible = [
                item
                for item in self.problem_type_ids
                if self.topic_by_problem_type[item] == topic_id
                and level in self.grades_by_problem_type[item]
            ]
            if not eligible:
                raise ValueError(f"chủ đề {topic_id} không có dạng bài cho lớp {level}")
            return eligible
        eligible = list(self.problem_types_by_grade.get(level, ()))
        if not eligible:
            raise ValueError(f"không có dạng bài nào cho lớp {level}")
        return eligible


def load_level_catalog(
    root: Path = REPOSITORY_ROOT,
    problem_types: Sequence[Mapping[str, Any]] | None = None,
) -> LevelCatalog:
    """Đọc và kiểm tra ``levels.json`` đối chiếu với danh mục dạng bài."""
    records = (
        list(problem_types) if problem_types is not None else load_problem_types(root)
    )
    problem_type_ids = tuple(str(record["problem_type_id"]) for record in records)
    topic_by_problem_type = {
        str(record["problem_type_id"]): str(record["topic_id"]) for record in records
    }
    catalog_topics = set(topic_by_problem_type.values())

    path = root / LEVELS_PATH
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: không đọc được bảng lớp: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path}: nội dung phải là đối tượng JSON")
    if raw.get("version") != 1:
        raise ValueError(f"{path}: version phải là 1")
    topic_raw = raw.get("topic_grades")
    override_raw = raw.get("problem_type_grades")
    if not isinstance(topic_raw, Mapping):
        raise ValueError(f"{path}: thiếu topic_grades")
    if override_raw is None:
        override_raw = {}
    if not isinstance(override_raw, Mapping):
        raise ValueError(f"{path}: problem_type_grades phải là đối tượng")

    topic_grades: dict[str, tuple[int, ...]] = {}
    for topic_id, value in topic_raw.items():
        if not isinstance(topic_id, str):
            raise ValueError(f"{path}: khoá chủ đề phải là chuỗi")
        topic_grades[topic_id] = _parse_grades(
            value, f"{path}: topic_grades[{topic_id}]"
        )
    missing_topics = sorted(catalog_topics - set(topic_grades))
    if missing_topics:
        raise ValueError(
            f"{path}: thiếu chủ đề trong topic_grades: {', '.join(missing_topics)}"
        )
    extra_topics = sorted(set(topic_grades) - catalog_topics)
    if extra_topics:
        raise ValueError(
            f"{path}: topic_grades có chủ đề lạ: {', '.join(extra_topics)}"
        )

    overrides: dict[str, tuple[int, ...]] = {}
    for problem_type_id, value in override_raw.items():
        if (
            not isinstance(problem_type_id, str)
            or problem_type_id not in problem_type_ids
        ):
            raise ValueError(
                f"{path}: problem_type_grades có khoá lạ: {problem_type_id!r}"
            )
        overrides[problem_type_id] = _parse_grades(
            value, f"{path}: problem_type_grades[{problem_type_id}]"
        )

    grades_by_problem_type: dict[str, frozenset[int]] = {}
    for problem_type_id in problem_type_ids:
        if problem_type_id in overrides:
            grades = overrides[problem_type_id]
        else:
            grades = topic_grades[topic_by_problem_type[problem_type_id]]
        grades_by_problem_type[problem_type_id] = frozenset(grades)

    problem_types_by_grade: dict[int, tuple[str, ...]] = {}
    for grade in sorted(VALID_GRADES):
        problem_types_by_grade[grade] = tuple(
            problem_type_id
            for problem_type_id in problem_type_ids
            if grade in grades_by_problem_type[problem_type_id]
        )
    return LevelCatalog(
        problem_type_ids=problem_type_ids,
        grades_by_problem_type=grades_by_problem_type,
        topic_by_problem_type=topic_by_problem_type,
        topic_grades=topic_grades,
        problem_types_by_grade=problem_types_by_grade,
        problem_types=tuple(records),
    )
