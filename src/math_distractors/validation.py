"""Kiểm tra phép tính và loại đáp án sai không hợp lệ (phần người 2).

Chứa các hàm helper hỗ trợ thuật toán và sàng lọc kết quả trả về. Dùng
``math_distractors.answers.normalize_answer`` và ``answers_equal`` để so sánh
đáp án theo mục 5 của ``docs/data_contract.md``.

Bản này chỉ kiểm tra cấu trúc và việc ``steps[step_index]`` khớp
``wrong_step`` sau khi chuẩn hoá khoảng trắng hai đầu; không kiểm tra số học
sâu hơn giữa các bước.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .answers import answers_equal, normalize_answer
from .models import CONTRACT_VERSION

REASON_CORRECT_ANSWER = "TRUNG_DAP_AN_DUNG"
REASON_DUPLICATE_ANSWER = "TRUNG_DAP_AN_KHAC"
REASON_UNPARSEABLE_ANSWER = "KHONG_PARSE_DUOC"
REASON_INCONSISTENT_STEPS = "BUOC_KHONG_NHAT_QUAN"
REASON_MISSING_FIELD = "THIEU_TRUONG"
REASON_INAPPLICABLE_ERROR = "LOI_KHONG_AP_DUNG"
REASON_CONTRACT_VERSION = "SAI_PHIEN_BAN"

REQUIRED_FIELDS = (
    "contract_version",
    "problem_type_id",
    "method_index",
    "step_index",
    "steps",
    "correct_step",
    "wrong_step",
    "final_answer",
    "error_id",
)

_STRING_FIELDS = (
    "problem_type_id",
    "correct_step",
    "wrong_step",
    "final_answer",
    "error_id",
)


@dataclass(frozen=True)
class ValidationResult:
    problem_type_id: str
    accepted: list[dict[str, Any]]
    rejected: list[dict[str, Any]]


def applicable_error_ids(
    problem_type_id: str, *, root: Path | None = None
) -> frozenset[str]:
    """Trả về tập ``error_id`` áp dụng cho một dạng bài."""
    base = root if root is not None else Path(__file__).resolve().parents[2]
    path = base / "data" / "labels" / "errors_labels.json"
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(catalog, list):
        return frozenset()
    result: set[str] = set()
    for record in catalog:
        if not isinstance(record, Mapping):
            continue
        error_id = record.get("error_id")
        applicable = record.get("applicable_problem_type_ids")
        if (
            isinstance(error_id, str)
            and isinstance(applicable, list)
            and problem_type_id in applicable
        ):
            result.add(error_id)
    return frozenset(result)


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_branch(
    branch: Mapping[str, Any],
    *,
    correct_answer: str,
    problem_type_id: str,
    applicable_errors: Collection[str],
) -> str | None:
    """Trả ``None`` nếu nhánh hợp lệ, ngược lại trả mã lý do loại đầu tiên."""
    if not isinstance(branch, Mapping):
        return REASON_MISSING_FIELD
    if any(field not in branch for field in REQUIRED_FIELDS):
        return REASON_MISSING_FIELD
    for field in _STRING_FIELDS:
        if not _is_non_empty_string(branch[field]):
            return REASON_MISSING_FIELD
    steps = branch["steps"]
    if (
        not isinstance(steps, (list, tuple))
        or len(steps) == 0
        or not all(_is_non_empty_string(step) for step in steps)
    ):
        return REASON_MISSING_FIELD
    for field in ("method_index", "step_index"):
        value = branch[field]
        if not _is_int(value) or value < 0:
            return REASON_MISSING_FIELD
    contract_version = branch["contract_version"]
    if not _is_int(contract_version) or contract_version != CONTRACT_VERSION:
        return REASON_CONTRACT_VERSION
    if branch["problem_type_id"].strip() != problem_type_id:
        return REASON_INAPPLICABLE_ERROR
    if branch["error_id"] not in applicable_errors:
        return REASON_INAPPLICABLE_ERROR
    step_index = branch["step_index"]
    if (
        step_index >= len(steps)
        or steps[step_index].strip() != branch["wrong_step"].strip()
    ):
        return REASON_INCONSISTENT_STEPS
    final_answer = branch["final_answer"]
    if normalize_answer(final_answer) is None:
        return REASON_UNPARSEABLE_ANSWER
    if isinstance(correct_answer, str) and answers_equal(final_answer, correct_answer):
        return REASON_CORRECT_ANSWER
    return None


def _safe_field(branch: Any, field: str) -> Any:
    if isinstance(branch, Mapping):
        value = branch.get(field, "")
        return value if isinstance(value, str) else ""
    return ""


def validate_branches(
    branches: Sequence[Mapping[str, Any]],
    *,
    correct_answer: str,
    problem_type_id: str | None = None,
    applicable_errors: Collection[str] | None = None,
    root: Path | None = None,
) -> ValidationResult:
    """Lọc danh sách nhánh theo hợp đồng dữ liệu, giữ nguyên thứ tự đầu vào."""
    if problem_type_id is None:
        problem_type_id = ""
        for branch in branches:
            if isinstance(branch, Mapping):
                value = branch.get("problem_type_id")
                if _is_non_empty_string(value):
                    problem_type_id = value
                    break
    if applicable_errors is None:
        applicable_errors = applicable_error_ids(problem_type_id, root=root)

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_answers: set[Any] = set()
    for branch in branches:
        reason = validate_branch(
            branch,
            correct_answer=correct_answer,
            problem_type_id=problem_type_id,
            applicable_errors=applicable_errors,
        )
        if reason is None:
            key = normalize_answer(branch["final_answer"])
            if key in seen_answers:
                reason = REASON_DUPLICATE_ANSWER
            else:
                seen_answers.add(key)
                accepted.append(dict(branch))
        if reason is not None:
            rejected.append(
                {
                    "final_answer": _safe_field(branch, "final_answer"),
                    "error_id": _safe_field(branch, "error_id"),
                    "reason": reason,
                }
            )
    return ValidationResult(
        problem_type_id=problem_type_id,
        accepted=accepted,
        rejected=rejected,
    )
