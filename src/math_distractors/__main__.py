"""Điểm bắt đầu của chương trình (phần người 2).

Chế độ mặc định nhận đầu vào là {Q, S0, A0}. Luồng: dựng ``Q`` từ đầu vào,
sinh các nhánh sai bằng generator, lọc nhánh bằng
``validation.validate_branches``, chấm điểm và xếp hạng bằng
``scoring.score_and_rank_distractors``, rồi in JSON kết quả có nhãn dữ liệu
giả lập.

Lệnh ``generate`` sinh câu hỏi mới theo lớp bằng LLM rồi chạy luồng đáp án
nhiễu cho từng câu.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .call_api_and_prompt.catalog import REPOSITORY_ROOT
from .call_api_and_prompt.llm import LLMConfigError, LLMError
from .call_api_and_prompt.pipeline import (
    build_default_generator,
    generate_branches,
    question_from_payload,
)
from .models import CONTRACT_VERSION
from .question_generation import (
    build_question_generator,
    generate_questions,
    rank_distractor_branches,
)
from .scoring import (
    ProbabilityScorer,
    StatsUnavailableError,
)


def build_result(
    payload: Mapping[str, Any],
    *,
    generator: Any,
    scorer: Any,
    root: Path = REPOSITORY_ROOT,
) -> dict[str, Any]:
    """Chạy một lượt xử lý kết quả từ đầu vào đến dict kết quả cuối."""
    q = question_from_payload(payload)
    branches = generate_branches(payload, generator)
    distractor = rank_distractor_branches(
        q,
        branches,
        generator=generator,
        scorer=scorer,
        root=root,
    )
    return {
        "contract_version": CONTRACT_VERSION,
        "input": {
            "question": q.question,
            "solution": list(q.solution),
            "answer": q.answer,
            "dataset_id": q.dataset_id,
        },
        "problem_type_id": distractor["problem_type_id"],
        "dataset_id": q.dataset_id,
        "data_source": "simulated",
        "ranked": distractor["ranked"],
        "rejected": distractor["rejected"],
    }


def _read_payload(source: str, stdin: Any) -> Mapping[str, Any]:
    if source == "-":
        text = stdin.read() if stdin is not None else sys.stdin.read()
    else:
        text = Path(source).read_text(encoding="utf-8")
    value = json.loads(text)
    if not isinstance(value, Mapping):
        raise ValueError("đầu vào phải là một đối tượng JSON")
    return value


def _write_error(stderr: Any, message: str) -> None:
    if stderr is not None:
        stderr.write(message + "\n")


def main(
    argv: Sequence[str] | None = None,
    *,
    generator: Any | None = None,
    scorer: Any | None = None,
    stdin: Any | None = None,
    stdout: Any | None = None,
    stderr: Any | None = None,
    root: Path = REPOSITORY_ROOT,
    question_generator: Any | None = None,
) -> int:
    """Chạy CLI; trả mã thoát 0/1/2/3."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    generate_mode = bool(arguments) and arguments[0] == "generate"
    parser_argv = arguments[1:] if generate_mode else arguments
    parser = argparse.ArgumentParser(
        description="Sinh, lọc, chấm điểm và xếp hạng đáp án nhiễu cho một bài toán."
    )
    parser.add_argument(
        "--input",
        "-i",
        default="-",
        help="tệp JSON đầu vào (mặc định '-' đọc từ stdin)",
    )
    parser.add_argument(
        "--max-methods",
        type=int,
        default=2,
        help="số hướng giải tối đa khi tự tạo generator (mặc định 2)",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="số khoảng trắng thụt lề của JSON đầu ra (mặc định 2)",
    )
    args = parser.parse_args(parser_argv)

    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr
    try:
        payload = _read_payload(args.input, stdin)
        selected_generator = generator
        if selected_generator is None:
            selected_generator = build_default_generator(
                root=root, max_methods=args.max_methods
            )
        selected_scorer = scorer
        if selected_scorer is None:
            selected_scorer = ProbabilityScorer(root=root)
        if generate_mode:
            selected_question_generator = question_generator
            if selected_question_generator is None:
                selected_question_generator = build_question_generator(
                    root=root,
                    llm=selected_generator.llm,
                    labeler=selected_generator.labeler,
                )
            output = generate_questions(
                payload,
                question_generator=selected_question_generator,
                generator=selected_generator,
                scorer=selected_scorer,
                root=root,
            )
        else:
            output = build_result(
                payload,
                generator=selected_generator,
                scorer=selected_scorer,
                root=root,
            )
    except LLMConfigError as exc:
        _write_error(err_stream, f"lỗi cấu hình: {exc}")
        return 2
    except LLMError as exc:
        _write_error(err_stream, f"lỗi LLM: {exc}")
        return 1
    except StatsUnavailableError as exc:
        _write_error(err_stream, f"thiếu bảng thống kê: {exc}")
        return 3
    except (ValueError, OSError) as exc:
        _write_error(err_stream, f"lỗi đầu vào: {exc}")
        return 2

    if out_stream is sys.stdout and hasattr(out_stream, "reconfigure"):
        try:
            out_stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError, OSError):
            pass
    out_stream.write(json.dumps(output, ensure_ascii=False, indent=args.indent) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
