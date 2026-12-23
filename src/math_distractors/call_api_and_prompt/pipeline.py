"""Entry point of the generation side for the result-processing side.

``generate_branches`` takes the system input of section 1 of
``docs/data_contract.md`` and returns the ``Branch`` records of section 2.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..models import DEFAULT_DATASET_ID, Q
from .catalog import REPOSITORY_ROOT, load_error_catalog
from .generate import DistractorGenerator
from .labeler import EmbeddingLabeler
from .llm import OpenAICompatibleClient


def question_from_payload(payload: Mapping[str, Any]) -> Q:
    """Validate the contract input and build a ``Q``."""
    if not isinstance(payload, Mapping):
        raise ValueError("payload must be a JSON object")
    missing = [key for key in ("question", "solution", "answer") if key not in payload]
    if missing:
        raise ValueError(f"payload is missing fields: {', '.join(missing)}")
    return Q(
        question=payload["question"],
        solution=payload["solution"],
        answer=payload["answer"],
        dataset_id=payload.get("dataset_id", DEFAULT_DATASET_ID),
    )


def load_env_file(path: Path) -> None:
    """Load KEY=VALUE pairs from a .env file without overriding the environment."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and value:
            os.environ.setdefault(key, value)


def build_default_generator(
    root: Path = REPOSITORY_ROOT, *, max_methods: int = 2
) -> DistractorGenerator:
    """Build a generator from .env/env configuration and local artifacts."""
    load_env_file(root / ".env")
    return DistractorGenerator(
        llm=OpenAICompatibleClient.from_env(),
        labeler=EmbeddingLabeler(root=root),
        error_catalog=load_error_catalog(root),
        max_methods=max_methods,
    )


def generate_branches(
    payload: Mapping[str, Any], generator: DistractorGenerator
) -> list[dict[str, Any]]:
    """Return the contract ``Branch`` records for one input payload."""
    q = question_from_payload(payload)
    return [branch.to_dict() for branch in generator.generate(q)]
