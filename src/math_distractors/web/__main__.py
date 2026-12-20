"""Chạy giao diện web cục bộ: ``python -m math_distractors.web``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m math_distractors.web",
        description="Chạy giao diện web cục bộ của MathDistract.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="địa chỉ lắng nghe (mặc định 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="cổng lắng nghe (mặc định 8000)",
    )
    parser.add_argument(
        "--max-methods",
        type=int,
        default=2,
        help="số hướng giải tối đa khi tự tạo generator (mặc định 2)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not 1 <= args.port <= 65535:
        parser.error("port phải nằm trong khoảng 1-65535")
    try:
        from .app import create_app
    except ImportError:
        sys.stderr.write('Thiếu Flask. Cài bằng: python -m pip install -e ".[web]"\n')
        return 2
    app = create_app(max_methods=args.max_methods)
    print(f"MathDistract web: http://{args.host}:{args.port}", flush=True)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
