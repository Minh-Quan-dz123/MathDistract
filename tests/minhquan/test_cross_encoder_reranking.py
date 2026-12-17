import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from math_distractors.labeling.cross_encoder import CrossEncoderReranker
from math_distractors.labeling.embedding_artifacts import build_artifacts
from math_distractors.labeling.label_content import label_problem_type

from .test_label_content import FakeEncoder, write_catalogs

HAS_OPTIONAL_MODEL_DEPS = all(
    importlib.util.find_spec(name) is not None
    for name in ("torch", "sentence_transformers")
)
requires_model_deps = unittest.skipUnless(
    HAS_OPTIONAL_MODEL_DEPS, "requires torch and sentence-transformers"
)


class FakeReranker:
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=np.float64)
        self.pairs = None

    def score(self, pairs):
        self.pairs = pairs
        return self.scores


class CrossEncoderRerankingTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        write_catalogs(self.root)
        self.artifact_dir = self.root / "data" / "embeddings"
        self.encoder = FakeEncoder()
        build_artifacts(self.root, self.artifact_dir, self.encoder)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_candidate_selection_rerank_order_and_score_identity(self):
        reranker = FakeReranker([0.1, 0.9])
        result = label_problem_type(
            "beta problem",
            root=self.root,
            artifact_dir=self.artifact_dir,
            encoder=self.encoder,
            rerank=True,
            candidate_k=2,
            reranker=reranker,
        )
        self.assertEqual(len(reranker.pairs), 2)
        self.assertIn("name: beta type", reranker.pairs[0][1])
        self.assertIn("name: alpha type", reranker.pairs[1][1])
        self.assertEqual(result.label_id, "P_ALPHA")
        self.assertEqual(result.reranker_score, 0.9)
        self.assertAlmostEqual(result.similarity, 0.0)

    def test_equal_reranker_scores_keep_candidate_order(self):
        result = label_problem_type(
            "beta problem",
            root=self.root,
            artifact_dir=self.artifact_dir,
            encoder=self.encoder,
            rerank=True,
            candidate_k=2,
            reranker=FakeReranker([0.5, 0.5]),
        )
        self.assertEqual(result.label_id, "P_BETA")
        self.assertEqual(result.reranker_score, 0.5)

    def test_default_labeler_keeps_biencoder_and_does_not_load_reranker(self):
        with patch(
            "math_distractors.labeling.label_content.CrossEncoderReranker",
            side_effect=AssertionError("default labeling must not load a reranker"),
        ):
            result = label_problem_type(
                "beta question",
                root=self.root,
                artifact_dir=self.artifact_dir,
                encoder=self.encoder,
            )
        self.assertEqual(result.label_id, "P_BETA")
        self.assertIsNone(result.reranker_score)

    def test_example_mask_removes_only_the_target_example_from_rerank_text(self):
        import json

        record = next(
            item
            for item in json.loads(
                (self.root / "data" / "labels" / "problem_types.json").read_text(
                    encoding="utf-8"
                )
            )
            if item["problem_type_id"] == "P_ALPHA"
        )
        from math_distractors.labeling.label_content import _problem_type_candidate_text

        candidate_text = _problem_type_candidate_text(record, excluded_example_index=0)
        self.assertNotIn("alpha example", candidate_text)
        self.assertIn("alpha second example", candidate_text)

    def test_validates_candidate_k_and_reranker_output(self):
        for invalid_k in (0, -1):
            with self.subTest(candidate_k=invalid_k):
                with self.assertRaisesRegex(
                    ValueError, "candidate_k must be a positive integer"
                ):
                    label_problem_type(
                        "beta question",
                        root=self.root,
                        artifact_dir=self.artifact_dir,
                        encoder=self.encoder,
                        rerank=True,
                        candidate_k=invalid_k,
                        reranker=FakeReranker([1.0]),
                    )

        with self.assertRaisesRegex(ValueError, "cannot exceed the number"):
            label_problem_type(
                "beta question",
                root=self.root,
                artifact_dir=self.artifact_dir,
                encoder=self.encoder,
                rerank=True,
                candidate_k=3,
                reranker=FakeReranker([1.0, 0.0, -1.0]),
            )
        with self.assertRaisesRegex(ValueError, "one finite score per candidate"):
            label_problem_type(
                "beta question",
                root=self.root,
                artifact_dir=self.artifact_dir,
                encoder=self.encoder,
                rerank=True,
                candidate_k=2,
                reranker=FakeReranker([float("nan")]),
            )

    @requires_model_deps
    def test_local_model_cache_miss_is_clear_and_never_downloads(self):
        with patch(
            "sentence_transformers.CrossEncoder",
            side_effect=OSError("model not cached"),
        ) as cross_encoder:
            with self.assertRaisesRegex(RuntimeError, "download_cross_encoder.py"):
                CrossEncoderReranker(device="cpu", local_files_only=True)
        self.assertEqual(cross_encoder.call_args.kwargs["local_files_only"], True)

    @requires_model_deps
    def test_auto_device_falls_back_to_cpu_without_cuda(self):
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("sentence_transformers.CrossEncoder") as cross_encoder,
        ):
            reranker = CrossEncoderReranker(device="auto", local_files_only=True)
        self.assertEqual(reranker.device, "cpu")
        self.assertEqual(cross_encoder.call_args.kwargs["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
