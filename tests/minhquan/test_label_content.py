import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from math_distractors.labeling.embedding_artifacts import (
    build_artifacts,
    load_artifacts,
)
from math_distractors.labeling.label_content import (
    label_error,
    label_problem_type,
    label_problem_type_candidates,
)


class FakeEncoder:
    model_id = "tests/fake-encoder"
    revision = "test-v1"

    def __init__(self):
        self.calls = 0
        self.batches = []

    def encode(self, texts):
        self.calls += 1
        self.batches.append(texts)
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "beta" in lowered:
                vectors.append([0.0, 1.0])
            elif "alpha" in lowered:
                vectors.append([1.0, 0.0])
            else:
                vectors.append([1.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


class TiedEncoder(FakeEncoder):
    def encode(self, texts):
        self.calls += 1
        self.batches.append(texts)
        return np.ones((len(texts), 2), dtype=np.float32)


def write_catalogs(root):
    labels = root / "data" / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    problem_types = [
        {
            "problem_type_id": "P_ALPHA",
            "topic": "Algebra",
            "name": "alpha type",
            "description": "alpha description",
            "examples": ["alpha example", "alpha second example"],
        },
        {
            "problem_type_id": "P_BETA",
            "topic": "Algebra",
            "name": "beta type",
            "description": "beta type",
            "examples": ["beta example"],
        },
    ]
    errors = [
        {
            "error_id": "E_ALPHA",
            "name": "alpha error",
            "description": "alpha error description",
            "applicable_problem_type_ids": ["P_ALPHA"],
            "examples": [
                {
                    "problem_type_id": "P_ALPHA",
                    "problem_example": "alpha problem",
                    "correct_step": None,
                    "incorrect_step": "alpha incorrect step",
                }
            ],
        },
        {
            "error_id": "E_BETA",
            "name": "beta error",
            "description": "beta error description",
            "applicable_problem_type_ids": ["P_BETA"],
            "examples": [
                {
                    "problem_type_id": "P_BETA",
                    "problem_example": "beta problem",
                    "correct_step": None,
                    "incorrect_step": "beta incorrect step",
                }
            ],
        },
    ]
    (labels / "problem_types.json").write_text(
        json.dumps(problem_types, ensure_ascii=False), encoding="utf-8"
    )
    (labels / "errors_labels.json").write_text(
        json.dumps(errors, ensure_ascii=False), encoding="utf-8"
    )


class EmbeddingLabelTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        write_catalogs(self.root)
        self.artifact_dir = self.root / "data" / "embeddings"
        self.encoder = FakeEncoder()

    def tearDown(self):
        self.temp_dir.cleanup()

    def build(self):
        return build_artifacts(self.root, self.artifact_dir, self.encoder)

    def test_build_cache_and_row_id_mapping(self):
        self.assertFalse(self.build())
        self.assertIn(
            "passage: topic: Algebra name: alpha type description: alpha description",
            self.encoder.batches[0],
        )
        self.assertIn(
            "passage: topic: Algebra name: beta type", self.encoder.batches[0]
        )
        self.assertEqual(
            self.encoder.batches[1],
            [
                "passage: example: alpha example",
                "passage: example: alpha second example",
                "passage: example: beta example",
            ],
        )
        calls_after_build = self.encoder.calls
        self.assertTrue(self.build())
        self.assertEqual(self.encoder.calls, calls_after_build)

        bundle = load_artifacts(
            self.root,
            self.artifact_dir,
            {"model_id": FakeEncoder.model_id, "revision": FakeEncoder.revision},
        )
        self.assertEqual(bundle.row_ids["problem_types"], ["P_ALPHA", "P_BETA"])
        self.assertEqual(
            bundle.row_ids["problem_type_examples"],
            ["P_ALPHA", "P_ALPHA", "P_BETA"],
        )
        self.assertEqual(bundle.example_indices, [0, 1, 0])
        self.assertEqual(bundle.row_ids["errors"], ["E_ALPHA", "E_BETA"])
        self.assertEqual(bundle.matrices["problem_types"].shape, (2, 2))
        self.assertEqual(bundle.matrices["problem_type_examples"].shape, (3, 2))
        manifest = json.loads(
            (self.artifact_dir / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["artifact_version"], 2)
        self.assertEqual(
            manifest["catalogs"]["problem_types"]["source_file"],
            "data/labels/problem_types.json",
        )
        self.assertEqual(
            manifest["catalogs"]["problem_types"]["id_field"], "problem_type_id"
        )
        self.assertEqual(
            bundle.applicable_problem_type_ids["errors"]["E_BETA"], ["P_BETA"]
        )
        self.assertEqual(
            manifest["catalogs"]["problem_type_examples"]["example_indices"], [0, 1, 0]
        )

    def test_top1_ids_similarity_and_applicability_filter(self):
        self.build()
        problem_match = label_problem_type(
            "beta question",
            root=self.root,
            artifact_dir=self.artifact_dir,
            encoder=self.encoder,
        )
        self.assertEqual(problem_match.label_id, "P_BETA")
        self.assertAlmostEqual(problem_match.similarity, 1.0)

        # The query aligns with E_ALPHA, but P_BETA permits only E_BETA.
        error_match = label_error(
            "alpha incorrect step",
            problem_type_id="P_BETA",
            root=self.root,
            artifact_dir=self.artifact_dir,
            encoder=self.encoder,
        )
        self.assertEqual(error_match.label_id, "E_BETA")
        self.assertAlmostEqual(error_match.similarity, 0.0)

    def test_equal_aggregated_scores_keep_catalog_order(self):
        tied_encoder = TiedEncoder()
        build_artifacts(self.root, self.artifact_dir, tied_encoder)
        match = label_problem_type(
            "an ambiguous query",
            root=self.root,
            artifact_dir=self.artifact_dir,
            encoder=tied_encoder,
        )
        self.assertEqual(match.label_id, "P_ALPHA")

    def test_force_rebuild_preserves_unchanged_error_matrix_bytes(self):
        self.build()
        errors_path = self.artifact_dir / "errors.npy"
        original_error_matrix = errors_path.read_bytes()
        calls_before_rebuild = self.encoder.calls

        self.assertFalse(
            build_artifacts(self.root, self.artifact_dir, self.encoder, force=True)
        )

        self.assertEqual(errors_path.read_bytes(), original_error_matrix)
        self.assertEqual(self.encoder.calls - calls_before_rebuild, 2)

    def test_manifest_rejects_stale_artifact_version_and_example_mapping(self):
        self.build()
        manifest_path = self.artifact_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["artifact_version"] = 1
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(
            ValueError, "unsupported or invalid artifact manifest version"
        ):
            load_artifacts(self.root, self.artifact_dir)

        manifest["artifact_version"] = 2
        manifest["catalogs"]["problem_type_examples"]["example_indices"] = [0, 0, 1]
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "example row mapping is inconsistent"):
            load_artifacts(self.root, self.artifact_dir)

    def test_rejects_empty_malformed_and_stale_catalogs(self):
        with self.assertRaisesRegex(ValueError, "non-empty JSON list"):
            (self.root / "data" / "labels" / "problem_types.json").write_text(
                "[]", encoding="utf-8"
            )
            self.build()

        write_catalogs(self.root)
        self.build()
        catalog_path = self.root / "data" / "labels" / "problem_types.json"
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        catalog[0]["name"] = "changed alpha type"
        catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "source catalogs are stale"):
            load_artifacts(self.root, self.artifact_dir)

        catalog_path.write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "valid UTF-8 JSON catalog"):
            self.build()

    def test_rejects_corrupted_matrix_and_empty_query(self):
        self.build()
        (self.artifact_dir / "errors.npy").write_bytes(b"not a numpy matrix")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_artifacts(self.root, self.artifact_dir)

        write_catalogs(self.root)
        for file_name in (
            "manifest.json",
            "problem_type_definitions.npy",
            "problem_type_examples.npy",
            "errors.npy",
        ):
            self.artifact_dir.joinpath(file_name).unlink(missing_ok=True)
        self.build()
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            label_problem_type(
                " ",
                root=self.root,
                artifact_dir=self.artifact_dir,
                encoder=self.encoder,
            )

    def test_top_k_candidates_order_and_validation(self):
        self.build()
        candidates = label_problem_type_candidates(
            "alpha question",
            k=2,
            root=self.root,
            artifact_dir=self.artifact_dir,
            encoder=self.encoder,
        )
        self.assertEqual(
            [match.label_id for match in candidates], ["P_ALPHA", "P_BETA"]
        )
        self.assertGreaterEqual(candidates[0].similarity, candidates[1].similarity)

        top1 = label_problem_type(
            "alpha question",
            root=self.root,
            artifact_dir=self.artifact_dir,
            encoder=self.encoder,
        )
        self.assertEqual(
            label_problem_type_candidates(
                "alpha question",
                k=1,
                root=self.root,
                artifact_dir=self.artifact_dir,
                encoder=self.encoder,
            ),
            [top1],
        )

        for bad_k in (True, 0, 3):
            with self.subTest(k=bad_k), self.assertRaises(ValueError):
                label_problem_type_candidates(
                    "alpha question",
                    k=bad_k,
                    root=self.root,
                    artifact_dir=self.artifact_dir,
                    encoder=self.encoder,
                )

    def test_rejects_unknown_and_inapplicable_problem_type(self):
        self.build()
        with self.assertRaisesRegex(ValueError, "unknown problem_type_id"):
            label_error(
                "alpha incorrect step",
                problem_type_id="NOT_A_TYPE",
                root=self.root,
                artifact_dir=self.artifact_dir,
                encoder=self.encoder,
            )


if __name__ == "__main__":
    unittest.main()
