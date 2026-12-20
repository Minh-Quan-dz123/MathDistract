"""Mẫu prompt cho việc sinh câu hỏi và giải độc lập."""

from __future__ import annotations

import json
from collections.abc import Mapping

DIFFICULTY_GUIDES = {
    "NHAN_BIET": "Áp dụng trực tiếp định nghĩa hoặc công thức vừa học.",
    "THONG_HIEU": "Cần biến đổi 2–3 bước để tới kết quả.",
    "VAN_DUNG": "Có bối cảnh thực tế hoặc kết hợp nhiều bước tính toán.",
}

QUESTION_SYSTEM = """\
Bạn là giáo viên Toán THCS ở Việt Nam, viết đề theo phong cách sách Kết nối \
tri thức với cuộc sống.

Nhiệm vụ: viết MỘT đề toán tiếng Việt tự chứa cho đúng dạng bài được yêu cầu.
Quy tắc:
- Đề phải đúng dạng bài, phù hợp với lớp được ghi rõ.
- Không sao chép nguyên văn ví dụ trong danh mục.
- Đáp án cuối phải xác định duy nhất.
- "solution" là lời giải từng bước ngắn gọn như học sinh trình bày.
- "answer" chỉ ghi giá trị cuối, ví dụ "4", "-3/2", "vô nghiệm"; không ghi \
"x = 4".

Chỉ trả về một đối tượng JSON dạng:
{"questions": [{"question": "...", "solution": ["...", "..."], "answer": "..."}]}
"""

SOLVE_SYSTEM = """\
Bạn là giáo viên Toán THCS ở Việt Nam. Hãy giải độc lập bài toán sau và chỉ \
ghi giá trị đáp án cuối, ví dụ "4", "-3/2", "vô nghiệm"; không ghi "x = 4".

Chỉ trả về một đối tượng JSON dạng:
{"answer": "..."}
"""


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _examples(problem_type: Mapping, limit: int) -> list[str]:
    raw = problem_type.get("examples", [])
    if not isinstance(raw, list):
        return []
    examples = [
        example.strip()
        for example in raw
        if isinstance(example, str) and example.strip()
    ]
    return examples[: max(limit, 0)]


def build_question_prompt(
    problem_type: Mapping,
    *,
    level: int,
    difficulty: str,
    example_limit: int = 3,
) -> tuple[str, str]:
    """Trả cặp ``(system, user)`` để sinh một câu hỏi cho dạng bài đích."""
    name = str(problem_type.get("name", "")).strip()
    description = str(problem_type.get("description", "")).strip()
    topic = str(problem_type.get("topic", "")).strip()
    examples = _examples(problem_type, example_limit)
    guide = DIFFICULTY_GUIDES.get(difficulty, difficulty)
    lines = [
        f"Chủ đề: {topic}",
        f"Dạng bài: {name}",
    ]
    if description and description != name:
        lines.append(f"Mô tả: {description}")
    if examples:
        lines.append("Ví dụ tham khảo (không chép nguyên văn):")
        lines.extend(f"- {example}" for example in examples)
    lines.extend(
        [
            f"Lớp: {level}",
            f"Mức độ: {difficulty} — {guide}",
            "Hãy viết đúng một đề bài theo dạng trên.",
        ]
    )
    return QUESTION_SYSTEM, "\n".join(lines)


def build_solve_prompt(question: str) -> tuple[str, str]:
    """Trả cặp ``(system, user)`` để giải độc lập một câu hỏi."""
    return SOLVE_SYSTEM, f"Đề: {question}\nHãy giải và trả lại đáp án cuối."
