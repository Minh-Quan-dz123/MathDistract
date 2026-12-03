import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from math_distractors.labeling.embedding_artifacts import (
    ArtifactBundle,
    aggregate_problem_type_scores,
)


def vector_with_cosine(value):
    return [value, (1 - value * value) ** 0.5]


class ProblemTypeAggregationTests(unittest.TestCase):
    def setUp(self):
        self.bundle = ArtifactBundle(
            matrices={
                "problem_types": np.asarray(
                    [vector_with_cosine(0.3), vector_with_cosine(0.3)],
                    dtype=np.float32,
                ),
                "problem_type_examples": np.asarray(
                    [
                        vector_with_cosine(0.99),
                        vector_with_cosine(0.98),
                        vector_with_cosine(0.10),
                        vector_with_cosine(0.85),
                    ],
                    dtype=np.float32,
                ),
                "errors": np.asarray([[1.0, 0.0]], dtype=np.float32),
            },
            row_ids={
                "problem_types": ["P_MANY", "P_ONE"],
                "problem_type_examples": [
                    "P_MANY",
                    "P_MANY",
                    "P_MANY",
                    "P_ONE",
                ],
                "errors": ["E"],
            },
            applicable_problem_type_ids={"errors": {"E": ["P_MANY"]}},
            model_fingerprint={"model_id": "test", "revision": "test"},
            example_indices=[0, 1, 2, 0],
        )

    def test_max_and_balanced_top_k_mean_compare_grouped_vectors(self):
        query = np.asarray([1.0, 0.0], dtype=np.float32)
        max_scores = aggregate_problem_type_scores(
            query, self.bundle, strategy="max"
        )
        balanced_scores = aggregate_problem_type_scores(
            query, self.bundle, strategy="balanced_top_k_mean", top_k=3
        )

        self.assertGreater(max_scores["P_MANY"], max_scores["P_ONE"])
        self.assertGreater(balanced_scores["P_ONE"], balanced_scores["P_MANY"])

    def test_evaluation_mask_excludes_only_selected_example_vector(self):
        query = np.asarray([1.0, 0.0], dtype=np.float32)
        full = aggregate_problem_type_scores(query, self.bundle, strategy="max")
        masked = aggregate_problem_type_scores(
            query,
            self.bundle,
            strategy="max",
            excluded_example_index=0,
        )
        self.assertAlmostEqual(full["P_MANY"], 0.99, places=5)
        self.assertLess(masked["P_MANY"], full["P_MANY"])
        self.assertAlmostEqual(masked["P_MANY"], 0.98, places=5)

    def test_ties_keep_catalog_order_and_invalid_mask_is_rejected(self):
        tied = ArtifactBundle(
            matrices={
                "problem_types": np.asarray(
                    [vector_with_cosine(0.4), vector_with_cosine(0.4)],
                    dtype=np.float32,
                ),
                "problem_type_examples": np.asarray(
                    [vector_with_cosine(0.4), vector_with_cosine(0.4)],
                    dtype=np.float32,
                ),
                "errors": np.asarray([[1.0, 0.0]], dtype=np.float32),
            },
            row_ids={
                "problem_types": ["P_FIRST", "P_SECOND"],
                "problem_type_examples": ["P_FIRST", "P_SECOND"],
                "errors": ["E"],
            },
            applicable_problem_type_ids={"errors": {"E": ["P_FIRST"]}},
            model_fingerprint={"model_id": "test", "revision": "test"},
            example_indices=[0, 0],
        )
        scores = aggregate_problem_type_scores(
            np.asarray([1.0, 0.0]), tied, strategy="balanced_top_k_mean"
        )
        self.assertEqual(scores["P_FIRST"], scores["P_SECOND"])
        with self.assertRaisesRegex(ValueError, "outside the embedding matrix"):
            aggregate_problem_type_scores(
                np.asarray([1.0, 0.0]),
                self.bundle,
                excluded_example_index=4,
            )

    def test_rejects_unknown_aggregation_and_invalid_top_k(self):
        with self.assertRaisesRegex(ValueError, "unknown problem-type aggregation"):
            aggregate_problem_type_scores(
                np.asarray([1.0, 0.0]), self.bundle, strategy="rerank"
            )
        with self.assertRaisesRegex(ValueError, "top_k must be a positive integer"):
            aggregate_problem_type_scores(
                np.asarray([1.0, 0.0]),
                self.bundle,
                strategy="balanced_top_k_mean",
                top_k=0,
            )


if __name__ == "__main__":
    unittest.main()
