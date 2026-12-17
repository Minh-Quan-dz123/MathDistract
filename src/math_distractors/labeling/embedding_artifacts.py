"""Local embedding model and validated catalog artifact storage."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
ARTIFACT_VERSION = 2
PREPROCESSING = {
    "version": "problem-type-multivector-v2",
    "query_prefix": "query: ",
    "catalog_prefix": "passage: ",
    "problem_type_definition_fields": ["topic", "name", "description"],
    "problem_type_example_field": "example",
    "problem_type_example_aggregation": {
        "strategies": ["max", "balanced_top_k_mean"],
        "default": "balanced_top_k_mean",
        "top_k": 3,
    },
    "error_fields": [
        "name",
        "description",
        "examples.problem_example",
        "examples.correct_step",
        "examples.incorrect_step",
    ],
}
PREPROCESSING_FINGERPRINT = hashlib.sha256(
    json.dumps(PREPROCESSING, sort_keys=True, ensure_ascii=False).encode("utf-8")
).hexdigest()
LEGACY_PREPROCESSING = {
    "version": "catalog-text-v1",
    "query_prefix": "query: ",
    "catalog_prefix": "passage: ",
    "problem_type_fields": ["name", "topic", "description", "examples"],
    "error_fields": [
        "name",
        "description",
        "examples.problem_example",
        "examples.correct_step",
        "examples.incorrect_step",
    ],
}
LEGACY_PREPROCESSING_FINGERPRINT = hashlib.sha256(
    json.dumps(LEGACY_PREPROCESSING, sort_keys=True, ensure_ascii=False).encode("utf-8")
).hexdigest()
LEGACY_ARTIFACT_VERSION = 1
CATALOG_FILES = {
    "problem_types": "data/labels/problem_types.json",
    "errors": "data/labels/errors_labels.json",
}
MATRIX_FILES = {
    "problem_types": "problem_type_definitions.npy",
    "problem_type_examples": "problem_type_examples.npy",
    "errors": "errors.npy",
}
ID_FIELDS = {
    "problem_types": "problem_type_id",
    "problem_type_examples": "problem_type_id",
    "errors": "error_id",
}
SOURCE_FILES = {
    "problem_types": "data/labels/problem_types.json",
    "problem_type_examples": "data/labels/problem_types.json",
    "errors": "data/labels/errors_labels.json",
}


class Encoder(Protocol):
    model_id: str
    revision: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


class LocalModelEncoder:
    """Sentence-Transformers wrapper; model weights and inference stay local."""

    def __init__(self, device: str = "auto", local_files_only: bool = False) -> None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Local embeddings require the optional packages in "
                "requirements-embeddings.txt; install them before building or labeling."
            ) from exc

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model_id = MODEL_ID
        self.revision = MODEL_REVISION
        self._model = SentenceTransformer(
            MODEL_ID,
            revision=MODEL_REVISION,
            device=device,
            local_files_only=local_files_only,
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self._model.encode(
                texts,
                batch_size=32,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )


@dataclass(frozen=True)
class ArtifactBundle:
    matrices: dict[str, np.ndarray]
    row_ids: dict[str, list[str]]
    applicable_problem_type_ids: dict[str, dict[str, list[str]]]
    model_fingerprint: dict[str, str]
    example_indices: list[int]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_data(root: Path) -> tuple[dict[str, list[dict]], dict[str, str]]:
    catalogs: dict[str, list[dict]] = {}
    source_hashes: dict[str, str] = {}
    for name, relative_path in CATALOG_FILES.items():
        path = root / relative_path
        try:
            raw = path.read_bytes()
            catalogs[name] = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"{path}: cannot read a valid UTF-8 JSON catalog: {exc}"
            ) from exc
        if not isinstance(catalogs[name], list) or not catalogs[name]:
            raise ValueError(f"{path}: catalog must be a non-empty JSON list")
        source_hashes[relative_path] = _sha256(raw)

    problem_ids = _validate_records(
        catalogs["problem_types"],
        "problem_type_id",
        root / CATALOG_FILES["problem_types"],
    )
    _validate_records(catalogs["errors"], "error_id", root / CATALOG_FILES["errors"])
    known_problems = set(problem_ids)
    for row_number, record in enumerate(catalogs["errors"], start=1):
        applicable = record.get("applicable_problem_type_ids")
        if not isinstance(applicable, list) or any(
            not isinstance(value, str) or not value.strip() for value in applicable
        ):
            raise ValueError(
                f"{root / CATALOG_FILES['errors']}:{row_number}: "
                "applicable_problem_type_ids must be a list of non-empty IDs"
            )
        unknown = set(applicable) - known_problems
        if unknown:
            raise ValueError(
                f"{root / CATALOG_FILES['errors']}:{row_number}: "
                f"unknown applicable problem type IDs: {sorted(unknown)}"
            )
    return catalogs, source_hashes


def _validate_records(records: list, id_key: str, path: Path) -> list[str]:
    ids: list[str] = []
    for row_number, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{row_number}: each catalog row must be an object")
        label_id = record.get(id_key)
        if not isinstance(label_id, str) or not label_id.strip():
            raise ValueError(f"{path}:{row_number}: missing non-empty {id_key}")
        if label_id in ids:
            raise ValueError(f"{path}:{row_number}: duplicate {id_key} {label_id!r}")
        ids.append(label_id)
    return ids


def _text(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{context}: expected text")
    return " ".join(value.split())


def _document(parts: list[str], context: str) -> str:
    document = " ".join(part for part in parts if part)
    if not document:
        raise ValueError(f"{context}: label text cannot be empty")
    return document


def _catalog_documents(
    catalogs: dict[str, list[dict]],
) -> tuple[
    dict[str, list[str]],
    dict[str, list[str]],
    dict[str, dict[str, list[str]]],
    list[int],
]:
    documents: dict[str, list[str]] = {
        "problem_types": [],
        "problem_type_examples": [],
        "errors": [],
    }
    row_ids: dict[str, list[str]] = {
        "problem_types": [],
        "problem_type_examples": [],
        "errors": [],
    }
    example_indices: list[int] = []
    applicable_by_error: dict[str, list[str]] = {}

    for record in catalogs["problem_types"]:
        label_id = record["problem_type_id"]
        row_ids["problem_types"].append(label_id)
        name = _text(record.get("name"), f"{label_id}.name")
        topic = _text(record.get("topic"), f"{label_id}.topic")
        description = _text(record.get("description"), f"{label_id}.description")
        parts = [f"topic: {topic}", f"name: {name}"]
        if description and description != name:
            parts.append(f"description: {description}")
        documents["problem_types"].append(_document(parts, label_id))

        examples = record.get("examples")
        if not isinstance(examples, list) or not examples:
            raise ValueError(f"{label_id}.examples: expected a non-empty list of text")
        for index, example in enumerate(examples):
            example_text = _text(example, f"{label_id}.examples[{index}]")
            documents["problem_type_examples"].append(
                _document([f"example: {example_text}"], f"{label_id}.examples[{index}]")
            )
            row_ids["problem_type_examples"].append(label_id)
            example_indices.append(index)

    for record in catalogs["errors"]:
        label_id = record["error_id"]
        row_ids["errors"].append(label_id)
        parts = [
            _text(record.get("name"), f"{label_id}.name"),
            _text(record.get("description"), f"{label_id}.description"),
        ]
        examples = record.get("examples")
        if not isinstance(examples, list):
            raise ValueError(f"{label_id}.examples: expected a list")
        for index, example in enumerate(examples, start=1):
            if not isinstance(example, dict):
                raise ValueError(f"{label_id}.examples[{index}]: expected an object")
            for field in ("problem_example", "correct_step", "incorrect_step"):
                value = example.get(field)
                if value is not None:
                    parts.append(_text(value, f"{label_id}.examples[{index}].{field}"))
        applicable_by_error[label_id] = list(record["applicable_problem_type_ids"])
        documents["errors"].append(_document(parts, label_id))

    return documents, row_ids, {"errors": applicable_by_error}, example_indices


def _encoder_fingerprint(encoder: Encoder) -> dict[str, str]:
    model_id = getattr(encoder, "model_id", None)
    revision = getattr(encoder, "revision", None)
    if (
        not isinstance(model_id, str)
        or not model_id
        or not isinstance(revision, str)
        or not revision
    ):
        raise ValueError("encoder must expose non-empty model_id and revision values")
    return {"model_id": model_id, "revision": revision}


def _artifact_paths(artifact_dir: Path) -> tuple[Path, dict[str, Path]]:
    return artifact_dir / "manifest.json", {
        name: artifact_dir / file_name for name, file_name in MATRIX_FILES.items()
    }


def _load_manifest(
    root: Path,
    artifact_dir: Path,
    expected_model: dict[str, str] | None = None,
) -> tuple[ArtifactBundle, dict]:
    manifest_path, matrix_paths = _artifact_paths(artifact_dir)
    if not manifest_path.is_file():
        raise ValueError(f"{manifest_path}: embedding manifest is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{manifest_path}: invalid embedding manifest: {exc}") from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("artifact_version") != ARTIFACT_VERSION
    ):
        raise ValueError(
            f"{manifest_path}: unsupported or invalid artifact manifest version; "
            "rebuild with --force"
        )

    catalogs, source_hashes = _source_data(root)
    if manifest.get("source_sha256") != source_hashes:
        raise ValueError(
            f"{manifest_path}: source catalogs are stale; "
            "rebuild explicitly with --force"
        )
    if manifest.get("preprocessing_fingerprint") != PREPROCESSING_FINGERPRINT:
        raise ValueError(
            f"{manifest_path}: preprocessing is stale; rebuild explicitly with --force"
        )
    model_fingerprint = manifest.get("model")
    if (
        not isinstance(model_fingerprint, dict)
        or not isinstance(model_fingerprint.get("model_id"), str)
        or not isinstance(model_fingerprint.get("revision"), str)
    ):
        raise ValueError(f"{manifest_path}: invalid model fingerprint")
    if expected_model is not None and model_fingerprint != expected_model:
        raise ValueError(
            f"{manifest_path}: model fingerprint differs from the requested model"
        )

    _, current_ids, current_applicable, current_example_indices = _catalog_documents(
        catalogs
    )
    manifest_catalogs = manifest.get("catalogs")
    if not isinstance(manifest_catalogs, dict):
        raise ValueError(f"{manifest_path}: missing catalog row mappings")
    matrices: dict[str, np.ndarray] = {}
    row_ids: dict[str, list[str]] = {}
    applicable: dict[str, dict[str, list[str]]] = {"errors": {}}
    expected_names = set(MATRIX_FILES)
    if set(manifest_catalogs) != expected_names:
        raise ValueError(
            f"{manifest_path}: catalog mappings are incomplete or inconsistent"
        )

    for name, path in matrix_paths.items():
        details = manifest_catalogs[name]
        if not isinstance(details, dict):
            raise ValueError(f"{manifest_path}: invalid {name} catalog metadata")
        ids = details.get("row_ids")
        if ids != current_ids[name]:
            raise ValueError(
                f"{manifest_path}: {name} row IDs do not match the source catalog"
            )
        if (
            details.get("source_file") != SOURCE_FILES[name]
            or details.get("id_field") != ID_FIELDS[name]
        ):
            raise ValueError(
                f"{manifest_path}: {name} source-row mapping is inconsistent"
            )
        if details.get("matrix_file") != path.name:
            raise ValueError(f"{manifest_path}: unexpected matrix filename for {name}")
        if details.get("applicable_problem_type_ids", {}) != current_applicable.get(
            name, {}
        ):
            raise ValueError(
                f"{manifest_path}: {name} applicability mapping is inconsistent"
            )
        if name == "problem_type_examples":
            if details.get("example_indices") != current_example_indices:
                raise ValueError(
                    f"{manifest_path}: problem-type example row mapping is inconsistent"
                )
        elif details.get("example_indices", []) not in ([], None):
            raise ValueError(f"{manifest_path}: unexpected example mapping for {name}")
        if not path.is_file():
            raise ValueError(f"{path}: matrix referenced by the manifest is missing")
        matrix_bytes = path.read_bytes()
        if _sha256(matrix_bytes) != details.get("matrix_sha256"):
            raise ValueError(f"{path}: matrix checksum does not match the manifest")
        try:
            matrix = np.load(path, allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{path}: invalid NumPy embedding matrix: {exc}") from exc
        expected_shape = [len(ids), details.get("dimension")]
        if (
            matrix.ndim != 2
            or list(matrix.shape) != expected_shape
            or details.get("shape") != expected_shape
            or not np.issubdtype(matrix.dtype, np.number)
            or not np.isfinite(matrix).all()
            or np.any(np.linalg.norm(matrix, axis=1) == 0)
        ):
            raise ValueError(
                f"{path}: invalid shape, dtype, or values for embedding matrix"
            )
        matrices[name] = np.asarray(matrix, dtype=np.float32)
        row_ids[name] = list(ids)
        if name == "errors":
            applicable["errors"] = current_applicable["errors"]

    bundle = ArtifactBundle(
        matrices, row_ids, applicable, model_fingerprint, current_example_indices
    )
    return bundle, manifest


def load_artifacts(
    root: Path,
    artifact_dir: Path,
    expected_model: dict[str, str] | None = None,
) -> ArtifactBundle:
    """Load matrices only when the manifest and current source catalogs agree."""
    bundle, _ = _load_manifest(root, artifact_dir, expected_model)
    return bundle


def _reusable_error_matrix(
    artifact_dir: Path,
    source_hashes: dict[str, str],
    current_ids: dict[str, list[str]],
    current_applicable: dict[str, dict[str, list[str]]],
    expected_model: dict[str, str],
) -> tuple[Path, np.ndarray] | None:
    """Keep the unchanged error matrix when rebuilding problem-type vectors."""
    manifest_path = artifact_dir / "manifest.json"
    error_path = artifact_dir / MATRIX_FILES["errors"]
    if not manifest_path.is_file() or not error_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict):
        return None
    version = manifest.get("artifact_version")
    if version == LEGACY_ARTIFACT_VERSION:
        if (
            manifest.get("preprocessing_fingerprint")
            != LEGACY_PREPROCESSING_FINGERPRINT
        ):
            return None
    elif version == ARTIFACT_VERSION:
        if manifest.get("preprocessing_fingerprint") != PREPROCESSING_FINGERPRINT:
            return None
    else:
        return None
    if manifest.get("model") != expected_model:
        return None
    prior_hashes = manifest.get("source_sha256")
    if (
        not isinstance(prior_hashes, dict)
        or prior_hashes.get(CATALOG_FILES["errors"])
        != source_hashes[CATALOG_FILES["errors"]]
    ):
        return None
    details_by_catalog = manifest.get("catalogs")
    details = (
        details_by_catalog.get("errors")
        if isinstance(details_by_catalog, dict)
        else None
    )
    if not isinstance(details, dict):
        return None
    if (
        details.get("matrix_file") != error_path.name
        or details.get("source_file") != CATALOG_FILES["errors"]
        or details.get("id_field") != ID_FIELDS["errors"]
        or details.get("row_ids") != current_ids["errors"]
        or details.get("applicable_problem_type_ids")
        != current_applicable.get("errors", {})
    ):
        return None
    try:
        raw = error_path.read_bytes()
        matrix = np.load(error_path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"{error_path}: cannot reuse unchanged error matrix: {exc}"
        ) from exc
    expected_shape = details.get("shape")
    if (
        _sha256(raw) != details.get("matrix_sha256")
        or not isinstance(expected_shape, list)
        or len(expected_shape) != 2
        or expected_shape[0] != len(current_ids["errors"])
        or details.get("dimension") != expected_shape[1]
        or matrix.ndim != 2
        or list(matrix.shape) != expected_shape
        or not np.issubdtype(matrix.dtype, np.number)
        or not np.isfinite(matrix).all()
        or np.any(np.linalg.norm(matrix, axis=1) == 0)
    ):
        raise ValueError(
            f"{error_path}: existing error matrix is invalid; refusing to replace it"
        )
    return error_path, np.asarray(matrix, dtype=np.float32)


def build_artifacts(
    root: Path,
    artifact_dir: Path,
    encoder: Encoder,
    force: bool = False,
) -> bool:
    """Create catalog matrices and a manifest; return True when cache was reused."""
    manifest_path, matrix_paths = _artifact_paths(artifact_dir)
    existing = [
        manifest_path.exists(),
        *(path.exists() for path in matrix_paths.values()),
    ]
    if any(existing) and not force:
        if all(existing):
            _load_manifest(root, artifact_dir, _encoder_fingerprint(encoder))
            return True
        raise ValueError(
            f"{artifact_dir}: incomplete embedding artifacts; "
            "rebuild explicitly with --force"
        )

    catalogs, source_hashes = _source_data(root)
    documents, row_ids, applicable, example_indices = _catalog_documents(catalogs)
    fingerprint = _encoder_fingerprint(encoder)
    reusable_errors = _reusable_error_matrix(
        artifact_dir, source_hashes, row_ids, applicable, fingerprint
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, dict] = {}
    temp_paths: list[tuple[Path, Path]] = []
    try:
        for name, path in matrix_paths.items():
            if name == "errors" and reusable_errors is not None:
                error_path, error_matrix = reusable_errors
                metadata[name] = {
                    "matrix_file": path.name,
                    "source_file": SOURCE_FILES[name],
                    "id_field": ID_FIELDS[name],
                    "matrix_sha256": _sha256(error_path.read_bytes()),
                    "shape": list(error_matrix.shape),
                    "dimension": int(error_matrix.shape[1]),
                    "row_ids": row_ids[name],
                    "applicable_problem_type_ids": applicable.get(name, {}),
                }
                continue
            encoded = np.asarray(
                encoder.encode([f"passage: {text}" for text in documents[name]]),
                dtype=np.float32,
            )
            if (
                encoded.ndim != 2
                or encoded.shape[0] != len(row_ids[name])
                or encoded.shape[1] == 0
                or not np.isfinite(encoded).all()
                or np.any(np.linalg.norm(encoded, axis=1) == 0)
            ):
                raise ValueError(f"encoder returned an invalid {name} embedding matrix")
            handle = tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{path.name}.",
                suffix=".tmp",
                dir=artifact_dir,
                delete=False,
            )
            temp_path = Path(handle.name)
            with handle:
                np.save(handle, encoded, allow_pickle=False)
            temp_paths.append((temp_path, path))
            metadata[name] = {
                "matrix_file": path.name,
                "source_file": SOURCE_FILES[name],
                "id_field": ID_FIELDS[name],
                "matrix_sha256": _sha256(temp_path.read_bytes()),
                "shape": list(encoded.shape),
                "dimension": int(encoded.shape[1]),
                "row_ids": row_ids[name],
                "applicable_problem_type_ids": applicable.get(name, {}),
            }
            if name == "problem_type_examples":
                metadata[name]["example_indices"] = example_indices

        manifest = {
            "artifact_version": ARTIFACT_VERSION,
            "model": fingerprint,
            "preprocessing_fingerprint": PREPROCESSING_FINGERPRINT,
            "source_sha256": source_hashes,
            "catalogs": metadata,
        }
        manifest_temp = tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".manifest.",
            suffix=".tmp",
            dir=artifact_dir,
            delete=False,
        )
        manifest_temp_path = Path(manifest_temp.name)
        with manifest_temp:
            manifest_temp.write(
                json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
            )
            manifest_temp.write(b"\n")
        for temp_path, target_path in temp_paths:
            os.replace(temp_path, target_path)
        os.replace(manifest_temp_path, manifest_path)
    finally:
        for temp_path, _ in temp_paths:
            if temp_path.exists():
                temp_path.unlink()
        if "manifest_temp_path" in locals() and manifest_temp_path.exists():
            manifest_temp_path.unlink()

    _load_manifest(root, artifact_dir, fingerprint)
    return False


def encode_query(encoder: Encoder, text: str) -> np.ndarray:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("query text must be a non-empty string")
    encoded = np.asarray(
        encoder.encode([f"query: {' '.join(text.split())}"]), dtype=np.float32
    )
    if encoded.ndim != 2 or encoded.shape[0] != 1 or encoded.shape[1] == 0:
        raise ValueError("encoder returned an invalid query embedding")
    vector = encoded[0]
    if not np.isfinite(vector).all() or np.linalg.norm(vector) == 0:
        raise ValueError("encoder returned a non-finite or zero query embedding")
    return vector


def cosine_top1(
    query: np.ndarray, matrix: np.ndarray, candidate_indices: list[int] | None = None
) -> tuple[int, float]:
    """Return the source row index and cosine similarity of the best candidate."""
    query = np.asarray(query, dtype=np.float64)
    matrix = np.asarray(matrix, dtype=np.float64)
    if query.ndim != 1 or matrix.ndim != 2 or matrix.shape[1] != query.shape[0]:
        raise ValueError("query and catalog embedding dimensions must agree")
    indices = (
        candidate_indices
        if candidate_indices is not None
        else list(range(matrix.shape[0]))
    )
    if not indices:
        raise ValueError("no eligible labels remain after filtering")
    if any(index < 0 or index >= matrix.shape[0] for index in indices):
        raise ValueError("candidate row index is outside the embedding matrix")
    candidates = matrix[indices]
    query_norm = np.linalg.norm(query)
    candidate_norms = np.linalg.norm(candidates, axis=1)
    if (
        query_norm == 0
        or np.any(candidate_norms == 0)
        or not np.isfinite(query).all()
        or not np.isfinite(candidates).all()
    ):
        raise ValueError("cosine similarity requires finite, non-zero embeddings")
    similarities = candidates @ query / (candidate_norms * query_norm)
    best_candidate_position = int(np.argmax(similarities))
    return indices[best_candidate_position], float(
        similarities[best_candidate_position]
    )


def aggregate_problem_type_scores(
    query: np.ndarray,
    bundle: ArtifactBundle,
    *,
    strategy: str = "balanced_top_k_mean",
    top_k: int = 3,
    excluded_example_index: int | None = None,
) -> dict[str, float]:
    """Aggregate definition/example cosine similarities into label scores.

    ``balanced_top_k_mean`` averages the definition score with the mean of at
    most ``top_k`` example scores. This caps example-count influence and gives
    each label equal definition/example weight. ``excluded_example_index`` is
    intended for leave-one-example-out evaluation, not production retrieval.
    """
    if strategy not in {"max", "balanced_top_k_mean"}:
        raise ValueError(f"unknown problem-type aggregation strategy: {strategy!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    definitions = bundle.matrices["problem_types"]
    examples = bundle.matrices["problem_type_examples"]
    query_vector = np.asarray(query, dtype=np.float64)
    if (
        query_vector.ndim != 1
        or definitions.ndim != 2
        or examples.ndim != 2
        or definitions.shape[1] != query_vector.shape[0]
        or examples.shape[1] != query_vector.shape[0]
    ):
        raise ValueError("query and problem-type embedding dimensions must agree")
    if (
        not np.isfinite(query_vector).all()
        or np.linalg.norm(query_vector) == 0
        or not np.isfinite(definitions).all()
        or not np.isfinite(examples).all()
        or np.any(np.linalg.norm(definitions, axis=1) == 0)
        or (examples.size and np.any(np.linalg.norm(examples, axis=1) == 0))
    ):
        raise ValueError(
            "problem-type similarities require finite, non-zero query embeddings"
        )
    if excluded_example_index is not None and not (
        0 <= excluded_example_index < len(bundle.row_ids["problem_type_examples"])
    ):
        raise ValueError("excluded example index is outside the embedding matrix")

    query_norm = np.linalg.norm(query_vector)
    definition_scores = (
        np.asarray(definitions, dtype=np.float64)
        @ query_vector
        / (np.linalg.norm(definitions, axis=1) * query_norm)
    )
    example_scores = (
        np.asarray(examples, dtype=np.float64)
        @ query_vector
        / (np.linalg.norm(examples, axis=1) * query_norm)
    )

    example_rows_by_label: dict[str, list[int]] = {
        label_id: [] for label_id in bundle.row_ids["problem_types"]
    }
    for index, label_id in enumerate(bundle.row_ids["problem_type_examples"]):
        example_rows_by_label[label_id].append(index)

    label_scores: dict[str, float] = {}
    for row_index, label_id in enumerate(bundle.row_ids["problem_types"]):
        matching_indices = [
            index
            for index in example_rows_by_label[label_id]
            if index != excluded_example_index
        ]
        label_example_scores = [
            float(example_scores[index]) for index in matching_indices
        ]
        definition_score = float(definition_scores[row_index])
        if strategy == "max":
            label_scores[label_id] = max([definition_score, *label_example_scores])
        elif label_example_scores:
            best_examples = sorted(label_example_scores, reverse=True)[:top_k]
            label_scores[label_id] = (
                definition_score + sum(best_examples) / len(best_examples)
            ) / 2
        else:
            label_scores[label_id] = definition_score
    return label_scores
