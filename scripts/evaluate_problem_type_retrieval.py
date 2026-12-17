#!/usr/bin/env python3
"""Compare leave-one-example-out problem-type retrieval strategies."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from math_distractors.labeling.embedding_artifacts import (  # noqa: E402
    ArtifactBundle,
    LocalModelEncoder,
    _catalog_documents,
    _source_data,
    _text,
    aggregate_problem_type_scores,
)


def _legacy_document(record: dict, excluded_example_index: int | None = None) -> str:
    parts = [
        _text(record.get(field), f"{record['problem_type_id']}.{field}")
        for field in ("name", "topic", "description")
    ]
    examples = record["examples"]
    parts.extend(
        _text(example, f"{record['problem_type_id']}.examples[{index}]")
        for index, example in enumerate(examples)
        if index != excluded_example_index
    )
    document = " ".join(part for part in parts if part)
    if not document:
        raise ValueError(f"{record['problem_type_id']}: legacy document is empty")
    return document


def _cosine_scores(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    query = np.asarray(query, dtype=np.float64)
    matrix = np.asarray(matrix, dtype=np.float64)
    return matrix @ query / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query))


def _metrics(
    rankings: list[list[str]], labels: list[str], top_k: int
) -> tuple[dict[str, float], Counter[tuple[str, str]]]:
    reciprocal_ranks = []
    top1 = 0
    top_k_hits = 0
    confusions: Counter[tuple[str, str]] = Counter()
    for ranking, expected in zip(rankings, labels, strict=True):
        rank = ranking.index(expected) + 1
        top1 += rank == 1
        top_k_hits += rank <= top_k
        reciprocal_ranks.append(1 / rank)
        if rank != 1:
            confusions[(expected, ranking[0])] += 1
    total = len(labels)
    return (
        {
            "top1": top1 / total,
            f"top{top_k}": top_k_hits / total,
            "mrr": sum(reciprocal_ranks) / total,
        },
        confusions,
    )


def evaluate(root: Path, device: str = "auto", top_k: int = 5) -> dict:
    catalogs, _ = _source_data(root)
    records = catalogs["problem_types"]
    _, row_ids, _, example_indices = _catalog_documents(catalogs)
    label_indices = {
        label_id: index for index, label_id in enumerate(row_ids["problem_types"])
    }
    example_queries = []
    for record in records:
        label_id = record["problem_type_id"]
        for local_index, text in enumerate(record["examples"]):
            example_queries.append((label_id, text, len(example_queries), local_index))

    encoder = LocalModelEncoder(device=device, local_files_only=True)
    baseline_docs = [_legacy_document(record) for record in records]
    query_vectors = encoder.encode(
        [f"query: {' '.join(text.split())}" for _, text, _, _ in example_queries]
    )
    baseline_vectors = encoder.encode([f"passage: {text}" for text in baseline_docs])

    masked_baseline_docs = [
        _legacy_document(
            records[label_indices[label_id]], excluded_example_index=local_index
        )
        for label_id, _, _, local_index in example_queries
    ]
    masked_baseline_vectors = encoder.encode(
        [f"passage: {text}" for text in masked_baseline_docs]
    )

    definition_texts, _, _, _ = _catalog_documents(catalogs)
    definition_vectors = encoder.encode(
        [f"passage: {text}" for text in definition_texts["problem_types"]]
    )
    example_vectors = encoder.encode(
        [f"passage: {text}" for text in definition_texts["problem_type_examples"]]
    )
    bundle = ArtifactBundle(
        matrices={
            "problem_types": definition_vectors,
            "problem_type_examples": example_vectors,
            "errors": np.zeros((0, definition_vectors.shape[1]), dtype=np.float32),
        },
        row_ids={
            "problem_types": row_ids["problem_types"],
            "problem_type_examples": row_ids["problem_type_examples"],
            "errors": [],
        },
        applicable_problem_type_ids={"errors": {}},
        model_fingerprint={
            "model_id": encoder.model_id,
            "revision": encoder.revision,
        },
        example_indices=example_indices,
    )

    strategies = ("max", "balanced_top_k_mean")
    rankings: dict[str, list[list[str]]] = {
        "baseline": [],
        **{s: [] for s in strategies},
    }
    gold_labels = []
    for query_index, (gold, _, vector_index, _) in enumerate(example_queries):
        query = query_vectors[vector_index]
        baseline_scores = _cosine_scores(query, baseline_vectors)
        baseline_scores[label_indices[gold]] = _cosine_scores(
            query, masked_baseline_vectors[query_index : query_index + 1]
        )[0]
        rankings["baseline"].append(
            [
                row_ids["problem_types"][index]
                for index in np.argsort(-baseline_scores, kind="stable")
            ]
        )
        for strategy in strategies:
            scores = aggregate_problem_type_scores(
                query,
                bundle,
                strategy=strategy,
                top_k=3,
                excluded_example_index=vector_index,
            )
            rankings[strategy].append(
                sorted(row_ids["problem_types"], key=scores.__getitem__, reverse=True)
            )
        gold_labels.append(gold)

    results = {}
    for strategy, ranking in rankings.items():
        metrics, confusions = _metrics(ranking, gold_labels, top_k)
        results[strategy] = {
            **metrics,
            "confusions": confusions,
        }
    return {
        "labels": len(records),
        "examples": len(example_queries),
        "examples_per_label_min": min(Counter(gold_labels).values()),
        "examples_per_label_max": max(Counter(gold_labels).values()),
        "top_k": top_k,
        "results": results,
        "rankings": rankings,
        "gold_labels": gold_labels,
        "queries": [text for _, text, _, _ in example_queries],
        "bundle": bundle,
        "encoder": encoder,
        "baseline_vectors": baseline_vectors,
        "label_indices": label_indices,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="inference device; auto selects CUDA when available, otherwise CPU",
    )
    parser.add_argument("--top-k", type=int, default=5, help="top-k retrieval metric")
    parser.add_argument(
        "--diagnostic",
        default="Tìm x, biết: 3x - 7 = 20",
        help="additional unlabeled diagnostic query",
    )
    args = parser.parse_args()
    try:
        results = evaluate(args.root.resolve(), args.device, args.top_k)
        print(
            f"Leave-one-example-out: {results['examples']} examples, "
            f"{results['labels']} labels; examples/label "
            f"{results['examples_per_label_min']}-{results['examples_per_label_max']}."
        )
        print(f"device={results['encoder'].device}")
        print(
            "Each tested catalog example vector was masked for its own query. "
            "Baseline target-label vectors were rebuilt without that example."
        )
        for strategy, result in results["results"].items():
            print(
                f"{strategy}: top1={result['top1']:.4f}, "
                f"top{args.top_k}={result[f'top{args.top_k}']:.4f}, "
                f"MRR={result['mrr']:.4f}"
            )
            common = result["confusions"].most_common(8)
            if common:
                print(
                    "  common confusions: "
                    + "; ".join(
                        f"{gold} -> {pred} ({count})" for (gold, pred), count in common
                    )
                )

        diagnostic_query = results["encoder"].encode(
            [f"query: {' '.join(args.diagnostic.split())}"]
        )[0]
        baseline_scores = _cosine_scores(diagnostic_query, results["baseline_vectors"])
        baseline_order = np.argsort(-baseline_scores, kind="stable")
        labels = results["bundle"].row_ids["problem_types"]
        print(
            "diagnostic query top-3: baseline="
            + ", ".join(labels[int(index)] for index in baseline_order[:3])
        )
        for strategy in ("max", "balanced_top_k_mean"):
            scores = aggregate_problem_type_scores(
                diagnostic_query, results["bundle"], strategy=strategy
            )
            ranking = sorted(labels, key=scores.__getitem__, reverse=True)
            print(f"  {strategy}=" + ", ".join(ranking[:3]))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
