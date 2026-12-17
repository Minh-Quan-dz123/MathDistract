#!/usr/bin/env python3
"""Evaluate optional cross-encoder reranking on leakage-safe label candidates."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_problem_type_retrieval as bi_evaluation  # noqa: E402
from math_distractors.labeling.cross_encoder import CrossEncoderReranker  # noqa: E402
from math_distractors.labeling.embedding_artifacts import (  # noqa: E402
    _source_data,
    aggregate_problem_type_scores,
)
from math_distractors.labeling.label_content import (
    _problem_type_candidate_text,  # noqa: E402
)

DEFAULT_CANDIDATE_K = (5, 7, 10, 15, 20)


def _reranker_metrics(rankings: list[list[str]], gold_labels: list[str]) -> dict:
    top1 = 0
    top5 = 0
    reciprocal_ranks = []
    confusions: Counter[tuple[str, str]] = Counter()
    for ranking, expected in zip(rankings, gold_labels, strict=True):
        if expected in ranking:
            rank = ranking.index(expected) + 1
            reciprocal_ranks.append(1 / rank)
            top1 += rank == 1
            top5 += rank <= 5
        else:
            reciprocal_ranks.append(0.0)
            confusions[(expected, ranking[0])] += 1
            continue
        if rank != 1:
            confusions[(expected, ranking[0])] += 1
    total = len(gold_labels)
    return {
        "top1": top1 / total,
        "top5": top5 / total,
        "mrr": sum(reciprocal_ranks) / total,
        "confusions": confusions,
    }


def evaluate_cross_encoder(
    root: Path, device: str = "auto", candidate_ks=DEFAULT_CANDIDATE_K
):
    if not candidate_ks or any(
        isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in candidate_ks
    ):
        raise ValueError("candidate_ks must contain positive integers")
    bi = bi_evaluation.evaluate(root, device="auto", top_k=5)
    if max(candidate_ks) > len(bi["bundle"].row_ids["problem_types"]):
        raise ValueError("candidate_k cannot exceed the number of problem-type labels")
    catalogs, _ = _source_data(root)
    records_by_id = {
        record["problem_type_id"]: record for record in catalogs["problem_types"]
    }
    labels = bi["bundle"].row_ids["problem_types"]
    query_vectors = bi["encoder"].encode(
        [f"query: {' '.join(text.split())}" for text in bi["queries"]]
    )
    max_k = max(candidate_ks)
    candidates_by_query: list[list[str]] = []
    query_candidate_ranges: list[tuple[int, int]] = []
    candidate_recall = {k: 0 for k in candidate_ks}
    pairs: list[tuple[str, str]] = []

    for query_index, (query, expected) in enumerate(
        zip(query_vectors, bi["gold_labels"], strict=True)
    ):
        scores = aggregate_problem_type_scores(
            query,
            bi["bundle"],
            strategy="balanced_top_k_mean",
            top_k=3,
            excluded_example_index=query_index,
        )
        candidates = sorted(labels, key=scores.__getitem__, reverse=True)[:max_k]
        candidates_by_query.append(candidates)
        for candidate_k in candidate_ks:
            candidate_recall[candidate_k] += expected in candidates[:candidate_k]

        start = len(pairs)
        local_example_index = bi["bundle"].example_indices[query_index]
        query_text = bi["queries"][query_index]
        for candidate_id in candidates:
            excluded = local_example_index if candidate_id == expected else None
            text = _problem_type_candidate_text(
                records_by_id[candidate_id], excluded_example_index=excluded
            )
            pairs.append((query_text, text))
        query_candidate_ranges.append((start, len(pairs)))

    reranker = CrossEncoderReranker(device=device, local_files_only=True)
    pair_scores = reranker.score(pairs)
    reranked: dict[int, list[list[str]]] = {k: [] for k in candidate_ks}
    diagnostic_query = "Tìm x, biết: 3x - 7 = 20"
    diagnostic_bi_vector = bi["encoder"].encode(
        [f"query: {' '.join(diagnostic_query.split())}"]
    )[0]
    diagnostic_bi_scores = aggregate_problem_type_scores(
        diagnostic_bi_vector,
        bi["bundle"],
        strategy="balanced_top_k_mean",
        top_k=3,
    )
    diagnostic_candidates = sorted(
        labels, key=diagnostic_bi_scores.__getitem__, reverse=True
    )[:max_k]
    diagnostic_pairs = [
        (diagnostic_query, _problem_type_candidate_text(records_by_id[label_id]))
        for label_id in diagnostic_candidates
    ]
    diagnostic_scores = reranker.score(diagnostic_pairs)
    diagnostic_ranking = [
        label_id
        for _, label_id in sorted(
            zip(diagnostic_scores, diagnostic_candidates, strict=True),
            key=lambda item: -item[0],
        )
    ]

    for query_index, (start, end) in enumerate(query_candidate_ranges):
        candidates = candidates_by_query[query_index]
        scores = pair_scores[start:end]
        order = np.argsort(-scores, kind="stable")
        for candidate_k in candidate_ks:
            reranked[candidate_k].append(
                [candidates[index] for index in order if index < candidate_k]
            )

    summaries = {}
    for candidate_k in candidate_ks:
        metrics = _reranker_metrics(reranked[candidate_k], bi["gold_labels"])
        summaries[candidate_k] = {
            **metrics,
            "candidate_recall": candidate_recall[candidate_k] / bi["examples"],
        }
    return {
        "bi": bi,
        "reranker": reranker,
        "candidate_ks": candidate_ks,
        "summaries": summaries,
        "diagnostic_query": diagnostic_query,
        "diagnostic_bi_candidates": diagnostic_candidates,
        "diagnostic_bi_scores": [
            diagnostic_bi_scores[label_id] for label_id in diagnostic_candidates
        ],
        "diagnostic_reranked": diagnostic_ranking,
        "diagnostic_scores": diagnostic_scores,
        "records_by_id": records_by_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="cross-encoder device; auto selects CUDA when available, otherwise CPU",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        nargs="+",
        default=list(DEFAULT_CANDIDATE_K),
        help="candidate counts to compare",
    )
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        result = evaluate_cross_encoder(
            args.root.resolve(), args.device, args.candidate_k
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    bi = result["bi"]
    print(
        f"Leakage-safe examples={bi['examples']} labels={bi['labels']} "
        f"examples/label={bi['examples_per_label_min']}-"
        f"{bi['examples_per_label_max']}; "
        f"cross-encoder device={result['reranker'].device}."
    )
    print(
        "Gold example row excluded from its own bi-encoder candidates "
        "and reranker text."
    )
    baseline = bi["results"]["baseline"]
    bi_encoder = bi["results"]["balanced_top_k_mean"]
    print(
        f"baseline top1/top5/MRR="
        f"{baseline['top1']:.4f}/{baseline['top5']:.4f}/{baseline['mrr']:.4f}"
    )
    print(
        f"bi-encoder top1/top5/MRR="
        f"{bi_encoder['top1']:.4f}/{bi_encoder['top5']:.4f}/{bi_encoder['mrr']:.4f}"
    )
    for k in result["candidate_ks"]:
        metrics = result["summaries"][k]
        print(
            f"K={k} recall@K={metrics['candidate_recall']:.4f}; "
            f"cross-encoder top1/top5/MRR="
            f"{metrics['top1']:.4f}/{metrics['top5']:.4f}/{metrics['mrr']:.4f}"
        )
    records = result["records_by_id"]
    print(f"Diagnostic query: {result['diagnostic_query']}")
    print("Before reranking:")
    for rank, label_id in enumerate(result["diagnostic_bi_candidates"][:10], 1):
        score = result["diagnostic_bi_scores"][rank - 1]
        print(f"  {rank}. {label_id} — {records[label_id]['name']} ({score:.6f})")
    print("After reranking:")
    for rank, label_id in enumerate(result["diagnostic_reranked"][:10], 1):
        score = result["diagnostic_scores"][
            result["diagnostic_bi_candidates"].index(label_id)
        ]
        print(f"  {rank}. {label_id} — {records[label_id]['name']} ({score:.6f})")


if __name__ == "__main__":
    main()
