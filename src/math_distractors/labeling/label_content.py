"""Assign stable problem-type and error IDs using local embedding artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cross_encoder import CrossEncoderReranker, Reranker
from .embedding_artifacts import (
    MODEL_ID,
    MODEL_REVISION,
    ArtifactBundle,
    Encoder,
    LocalModelEncoder,
    aggregate_problem_type_scores,
    cosine_top1,
    encode_query,
    load_artifacts,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class LabelMatch:
    label_id: str
    similarity: float
    reranker_score: float | None = None


def _problem_type_candidate_text(
    record: dict, excluded_example_index: int | None = None
) -> str:
    """Build field-labeled text for a cross-encoder candidate."""
    label_id = record["problem_type_id"]
    parts = [
        f"topic: {' '.join(record['topic'].split())}",
        f"name: {' '.join(record['name'].split())}",
    ]
    description = " ".join(record["description"].split())
    if description and description != " ".join(record["name"].split()):
        parts.append(f"description: {description}")
    examples = record["examples"]
    if not isinstance(examples, list) or not examples:
        raise ValueError(f"{label_id}.examples: expected a non-empty list of text")
    for index, example in enumerate(examples):
        if index != excluded_example_index:
            parts.append(f"example: {' '.join(example.split())}")
    return " ".join(parts)


def _load(
    root: Path, artifact_dir: Path | None, encoder: Encoder | None
) -> tuple[ArtifactBundle, Encoder]:
    path = artifact_dir or root / "data" / "embeddings"
    if not path.is_absolute():
        path = root / path
    bundle = load_artifacts(root, path)
    if encoder is None:
        expected = {"model_id": MODEL_ID, "revision": MODEL_REVISION}
        if bundle.model_fingerprint != expected:
            raise ValueError(
                "the cached artifacts use a model version unsupported by this labeler"
            )
        selected_encoder = LocalModelEncoder()
    else:
        selected_encoder = encoder
    fingerprint = {
        "model_id": getattr(selected_encoder, "model_id", None),
        "revision": getattr(selected_encoder, "revision", None),
    }
    if fingerprint != bundle.model_fingerprint:
        raise ValueError(
            "query encoder model/version does not match the cached catalog embeddings"
        )
    return bundle, selected_encoder


def label_problem_type_candidates(
    question: str,
    *,
    k: int = 3,
    root: Path = REPOSITORY_ROOT,
    artifact_dir: Path | None = None,
    encoder: Encoder | None = None,
    aggregation: str = "balanced_top_k_mean",
    top_k: int = 3,
) -> list[LabelMatch]:
    """Return up to ``k`` closest problem-type matches, best first."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("query text must be a non-empty string")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    bundle, selected_encoder = _load(root, artifact_dir, encoder)
    query = encode_query(selected_encoder, question)
    scores = aggregate_problem_type_scores(
        query, bundle, strategy=aggregation, top_k=top_k
    )
    label_ids = bundle.row_ids["problem_types"]
    if k > len(label_ids):
        raise ValueError(
            f"k cannot exceed the number of problem-type labels ({len(label_ids)})"
        )
    candidates = sorted(label_ids, key=scores.__getitem__, reverse=True)
    return [LabelMatch(label_id, scores[label_id]) for label_id in candidates[:k]]


def label_problem_type(
    question: str,
    *,
    root: Path = REPOSITORY_ROOT,
    artifact_dir: Path | None = None,
    encoder: Encoder | None = None,
    aggregation: str = "balanced_top_k_mean",
    top_k: int = 3,
    rerank: bool = False,
    candidate_k: int = 15,
    reranker: Reranker | None = None,
) -> LabelMatch:
    """Return the closest problem-type ID, optionally reranked locally.

    With reranking enabled, ``similarity`` remains the bi-encoder score and
    ``reranker_score`` contains the cross-encoder score. Reranking is opt-in;
    ordinary calls preserve their previous behavior and do not load a second
    model.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("query text must be a non-empty string")
    if not isinstance(rerank, bool):
        raise ValueError("rerank must be a boolean")
    if (
        isinstance(candidate_k, bool)
        or not isinstance(candidate_k, int)
        or candidate_k < 1
    ):
        raise ValueError("candidate_k must be a positive integer")
    if not rerank and reranker is None:
        return label_problem_type_candidates(
            question,
            k=1,
            root=root,
            artifact_dir=artifact_dir,
            encoder=encoder,
            aggregation=aggregation,
            top_k=top_k,
        )[0]

    bundle, selected_encoder = _load(root, artifact_dir, encoder)
    query = encode_query(selected_encoder, question)
    scores = aggregate_problem_type_scores(
        query, bundle, strategy=aggregation, top_k=top_k
    )
    label_ids = bundle.row_ids["problem_types"]
    candidates = sorted(label_ids, key=scores.__getitem__, reverse=True)
    if candidate_k > len(label_ids):
        raise ValueError(
            "candidate_k cannot exceed the number of problem-type labels "
            f"({len(label_ids)})"
        )
    selected_reranker = reranker if reranker is not None else CrossEncoderReranker()
    catalog_path = root / "data" / "labels" / "problem_types.json"
    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"{catalog_path}: cannot read problem-type catalog: {exc}"
        ) from exc
    records_by_id = {record.get("problem_type_id"): record for record in catalog}
    if set(records_by_id) != set(label_ids):
        raise ValueError("problem-type catalog IDs do not match the embedding artifact")
    candidate_ids = candidates[:candidate_k]
    pairs = [
        (question, _problem_type_candidate_text(records_by_id[label_id]))
        for label_id in candidate_ids
    ]
    reranker_scores = np.asarray(selected_reranker.score(pairs), dtype=np.float64)
    if (
        reranker_scores.ndim != 1
        or reranker_scores.shape[0] != len(candidate_ids)
        or not np.isfinite(reranker_scores).all()
    ):
        raise ValueError("reranker must return one finite score per candidate")
    best_position = max(
        range(len(candidate_ids)), key=lambda index: (reranker_scores[index], -index)
    )
    label_id = candidate_ids[best_position]
    return LabelMatch(
        label_id=label_id,
        similarity=scores[label_id],
        reranker_score=float(reranker_scores[best_position]),
    )


def label_error(
    incorrect_step: str,
    *,
    context: str = "",
    problem_type_id: str | None = None,
    root: Path = REPOSITORY_ROOT,
    artifact_dir: Path | None = None,
    encoder: Encoder | None = None,
) -> LabelMatch:
    """Return the closest applicable error ID and its cosine similarity."""
    if not isinstance(incorrect_step, str) or not isinstance(context, str):
        raise ValueError("incorrect_step and context must be strings")
    bundle, selected_encoder = _load(root, artifact_dir, encoder)
    query_text = " ".join(
        part.strip() for part in (context, incorrect_step) if part.strip()
    )
    query = encode_query(selected_encoder, query_text)
    row_ids = bundle.row_ids["errors"]
    if problem_type_id is None:
        candidates = list(range(len(row_ids)))
    else:
        known_problem_ids = set(bundle.row_ids["problem_types"])
        if problem_type_id not in known_problem_ids:
            raise ValueError(f"unknown problem_type_id: {problem_type_id!r}")
        applicable = bundle.applicable_problem_type_ids["errors"]
        candidates = [
            index
            for index, error_id in enumerate(row_ids)
            if problem_type_id in applicable[error_id]
        ]
    row_index, similarity = cosine_top1(query, bundle.matrices["errors"], candidates)
    return LabelMatch(row_ids[row_index], similarity)
