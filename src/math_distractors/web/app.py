"""Ứng dụng Flask cục bộ cho MathDistract."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from ..call_api_and_prompt.catalog import REPOSITORY_ROOT
from ..call_api_and_prompt.llm import LLMConfigError, LLMError
from ..scoring import StatsUnavailableError
from .service import MAX_PAYLOAD_BYTES, WebService


def _error_response(status: int, code: str, message: str) -> tuple[Any, int]:
    return jsonify({"error": {"code": code, "message": message}}), status


def create_app(
    *,
    root: Path = REPOSITORY_ROOT,
    generator: Any | None = None,
    scorer: Any | None = None,
    question_generator: Any | None = None,
    max_methods: int = 2,
) -> Flask:
    """Tạo ứng dụng Flask bọc ``WebService``."""
    app = Flask(__name__)
    app.json.ensure_ascii = False
    app.config["MAX_CONTENT_LENGTH"] = MAX_PAYLOAD_BYTES
    service = WebService(
        root=root,
        generator=generator,
        scorer=scorer,
        question_generator=question_generator,
        max_methods=max_methods,
    )

    def _json_body() -> Mapping[str, Any]:
        data = request.get_json(silent=True)
        if not isinstance(data, Mapping):
            raise ValueError("dữ liệu gửi lên phải là một đối tượng JSON")
        return data

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/api/catalog")
    def catalog() -> Any:
        return jsonify(service.catalog())

    @app.post("/api/distractors")
    def distractors() -> Any:
        return jsonify(service.run_distractors(_json_body()))

    @app.post("/api/generate")
    def generate() -> Any:
        return jsonify(service.run_generate(_json_body()))

    @app.errorhandler(ValueError)
    def handle_value_error(exc: ValueError) -> tuple[Any, int]:
        return _error_response(400, "invalid_input", f"lỗi đầu vào: {exc}")

    @app.errorhandler(RequestEntityTooLarge)
    def handle_too_large(exc: RequestEntityTooLarge) -> tuple[Any, int]:
        return _error_response(413, "payload_too_large", "dữ liệu gửi lên quá lớn")

    @app.errorhandler(LLMConfigError)
    def handle_llm_config(exc: LLMConfigError) -> tuple[Any, int]:
        return _error_response(503, "llm_config", f"lỗi cấu hình: {exc}")

    @app.errorhandler(LLMError)
    def handle_llm_error(exc: LLMError) -> tuple[Any, int]:
        return _error_response(502, "llm_error", f"lỗi LLM: {exc}")

    @app.errorhandler(StatsUnavailableError)
    def handle_stats_error(exc: StatsUnavailableError) -> tuple[Any, int]:
        return _error_response(500, "stats_unavailable", f"thiếu bảng thống kê: {exc}")

    @app.errorhandler(OSError)
    def handle_os_error(exc: OSError) -> tuple[Any, int]:
        return _error_response(500, "io_error", f"lỗi hệ thống: {exc}")

    @app.errorhandler(Exception)
    def handle_unexpected(exc: Exception) -> Any:
        if isinstance(exc, HTTPException):
            return exc
        app.logger.exception("lỗi máy chủ không xác định")
        return _error_response(500, "internal_error", "lỗi máy chủ không xác định")

    return app
