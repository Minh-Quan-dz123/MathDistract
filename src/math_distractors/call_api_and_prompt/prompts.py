"""Prompt templates for generating solution methods and injecting errors.

Each ``build_*`` function returns a ``(system, user)`` pair. All prompts ask
for a single JSON object so the client can request JSON mode.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

MAX_ERROR_EXAMPLES = 2

METHODS_SYSTEM = """\
Bạn là giáo viên Toán THCS ở Việt Nam. Bạn viết lời giải từng bước, mỗi bước \
là một phép biến đổi hoặc một phép tính, ngắn gọn như học sinh trình bày.

Nhiệm vụ: đưa ra các HƯỚNG GIẢI KHÁC với lời giải mẫu cho cùng một bài toán.
Quy tắc:
- Hướng giải khác nghĩa là dùng phép biến đổi hoặc phương pháp khác.
- KHÔNG gộp hay tách bước của lời giải mẫu, KHÔNG chỉ đổi cách viết rồi coi đó \
là hướng mới.
- Mọi hướng giải phải đúng và cho cùng đáp án với đáp án mẫu.
- Nếu bài chỉ có một cách giải hợp lý, trả về danh sách rỗng.
- "final_answer" chỉ ghi giá trị, ví dụ "4", "-3/2", "vô nghiệm"; không ghi \
"x = 4".

Chỉ trả về một đối tượng JSON dạng:
{"methods": [{"strategy": "...", "steps": ["...", "..."], "final_answer": "..."}]}
"""

METHODS_EXAMPLE = """\
Ví dụ:
Đề: Giải phương trình 2x + 3 = 11.
Lời giải mẫu: ["2x + 3 = 11", "2x = 11 - 3", "2x = 8", "x = 4"]
Đáp án mẫu: 4
Kết quả hợp lệ:
{"methods": [{"strategy": "Chia hai vế cho 2 trước", \
"steps": ["2x + 3 = 11", "x + 3/2 = 11/2", "x = 11/2 - 3/2", "x = 4"], \
"final_answer": "4"}]}
"""

INJECT_SYSTEM = """\
Bạn mô phỏng lỗi sai thường gặp của học sinh THCS Việt Nam khi giải toán.

Bạn nhận một lời giải đúng, một bước được chọn và danh sách lỗi cho phép. Với \
mỗi lỗi có thể xảy ra tự nhiên ở bước đó, hãy viết lại bước đó như một học sinh \
mắc đúng lỗi ấy, rồi giải tiếp đến đáp án cuối.
Quy tắc:
- Chỉ bước được chọn bị sai, và chỉ sai đúng kiểu lỗi ghi trong "error_id".
- Các bước sau ("following_steps") phải tính ĐÚNG dựa trên kết quả đã sai: \
không sửa lại cho ra đáp án đúng, không mắc thêm lỗi nào khác.
- Không chép lại các bước trước bước được chọn.
- Bỏ qua lỗi không thể xảy ra ở bước này; không bịa lỗi ngoài danh sách.
- "error_description" mô tả ngắn học sinh đã làm sai gì ở bước này.
- "final_answer" chỉ ghi giá trị, ví dụ "7", "-3/2", "vô nghiệm"; không ghi \
"x = 7".

Chỉ trả về một đối tượng JSON dạng:
{"injections": [{"error_id": "...", "error_description": "...", \
"wrong_step": "...", "following_steps": ["..."], "final_answer": "..."}]}
"""

INJECT_EXAMPLE = """\
Ví dụ:
Đề: Giải phương trình 2x + 3 = 11.
Lời giải đúng: ["2x + 3 = 11", "2x = 11 - 3", "2x = 8", "x = 4"]
Bước được chọn (chỉ số 1): "2x = 11 - 3"
Lỗi cho phép: CHUYENVEKHONGDOIDAU
Kết quả hợp lệ:
{"injections": [{"error_id": "CHUYENVEKHONGDOIDAU", \
"error_description": "Chuyển 3 sang vế phải nhưng giữ dấu cộng", \
"wrong_step": "2x = 11 + 3", "following_steps": ["2x = 14", "x = 7"], \
"final_answer": "7"}]}
"""


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _format_errors(
    errors: Sequence[Mapping], problem_type_id: str | None = None
) -> str:
    """List errors with up to two examples, same problem type first."""
    lines = []
    for error in errors:
        examples = sorted(
            (
                example
                for example in error.get("examples", [])
                if example.get("incorrect_step")
            ),
            key=lambda example: example.get("problem_type_id") != problem_type_id,
        )
        examples = [example["incorrect_step"] for example in examples][
            :MAX_ERROR_EXAMPLES
        ]
        line = f"- {error['error_id']}: {error['name']}"
        if examples:
            line += f" Ví dụ: {_json(examples)}"
        lines.append(line)
    return "\n".join(lines)


def build_methods_prompt(
    question: str, solution: Sequence[str], answer: str, max_methods: int
) -> tuple[str, str]:
    user = (
        f"{METHODS_EXAMPLE}\n"
        f"Đề: {question}\n"
        f"Lời giải mẫu: {_json(list(solution))}\n"
        f"Đáp án mẫu: {answer}\n"
        f"Hãy đưa ra tối đa {max_methods} hướng giải khác."
    )
    return METHODS_SYSTEM, user


def build_injection_prompt(
    question: str,
    steps: Sequence[str],
    step_index: int,
    errors: Sequence[Mapping],
    *,
    problem_type_id: str | None = None,
) -> tuple[str, str]:
    user = (
        f"{INJECT_EXAMPLE}\n"
        f"Đề: {question}\n"
        f"Lời giải đúng: {_json(list(steps))}\n"
        f"Bước được chọn (chỉ số {step_index}): {_json(steps[step_index])}\n"
        f"Lỗi cho phép:\n{_format_errors(errors, problem_type_id)}"
    )
    return INJECT_SYSTEM, user


def build_injection_retry_prompt(
    question: str,
    steps: Sequence[str],
    step_index: int,
    error: Mapping,
    previous: Mapping,
    correct_answer: str,
    *,
    problem_type_id: str | None = None,
) -> tuple[str, str]:
    """Ask again for one error whose previous answer equalled the correct one."""
    _, user = build_injection_prompt(
        question, steps, step_index, [error], problem_type_id=problem_type_id
    )
    user += (
        f"\n\nLần trước bạn trả về: {_json(dict(previous))}\n"
        f'Đáp án cuối vẫn trùng đáp án đúng "{correct_answer}". Hãy tiêm lỗi '
        f"{error['error_id']} theo cách khác để đáp án cuối khác đáp án đúng. "
        'Chỉ trả về một phần tử trong "injections".'
    )
    return INJECT_SYSTEM, user
