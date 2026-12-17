"""Load the error catalog used to choose errors for injection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
ERROR_CATALOG_PATH = Path("data") / "labels" / "errors_labels.json"


def load_error_catalog(root: Path = REPOSITORY_ROOT) -> list[dict[str, Any]]:
    """Read ``errors_labels.json`` and check the fields the generator uses."""
    path = root / ERROR_CATALOG_PATH
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(catalog, list):
        raise ValueError(f"{path}: expected a list of errors")
    for position, record in enumerate(catalog):
        if not (
            isinstance(record, dict)
            and isinstance(record.get("error_id"), str)
            and isinstance(record.get("name"), str)
            and isinstance(record.get("applicable_problem_type_ids"), list)
        ):
            raise ValueError(f"{path}[{position}]: invalid error record")
    return catalog
