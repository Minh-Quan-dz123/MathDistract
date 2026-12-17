import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from math_distractors.call_api_and_prompt.labeler import EmbeddingLabeler

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class KeywordEncoder:
    """Map text containing "alpha" or "beta" to orthogonal unit vectors."""

    model_id = "tests/keyword-encoder"
    revision = "test-v1"

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        import numpy as np

        self.calls += 1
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


def write_catalogs(root):
    labels = root / "data" / "labels"
    labels.mkdir(parents=True)
    problem_types = [
        {
            "problem_type_id": f"P_{name.upper()}",
            "topic": "Algebra",
            "name": f"{name} type",
            "description": f"{name} description",
            "examples": [f"{name} example"],
        }
        for name in ("alpha", "beta")
    ]
    errors = [
        {
            "error_id": f"E_{name.upper()}",
            "name": f"{name} error",
            "description": f"{name} error description",
            "applicable_problem_type_ids": [f"P_{name.upper()}"],
            "examples": [
                {
                    "problem_type_id": f"P_{name.upper()}",
                    "problem_example": f"{name} problem",
                    "correct_step": None,
                    "incorrect_step": f"{name} incorrect step",
                }
            ],
        }
        for name in ("alpha", "beta")
    ]
    for filename, records in (
        ("problem_types.json", problem_types),
        ("errors_labels.json", errors),
    ):
        (labels / filename).write_text(json.dumps(records), encoding="utf-8")


@unittest.skipUnless(HAS_NUMPY, "numpy is required for embedding artifacts")
class EmbeddingLabelerTests(unittest.TestCase):
    def test_reuses_one_encoder_with_cached_artifacts(self):
        from math_distractors.labeling.embedding_artifacts import build_artifacts

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            write_catalogs(root)
            encoder = KeywordEncoder()
            build_artifacts(root, root / "data" / "embeddings", encoder)
            labeler = EmbeddingLabeler(encoder=encoder, root=root)

            self.assertEqual(labeler.problem_type("beta?").label_id, "P_BETA")
            match = labeler.error(
                "alpha wrong", context="alpha", problem_type_id="P_ALPHA"
            )
            self.assertEqual(match.label_id, "E_ALPHA")
            self.assertIs(labeler.encoder, encoder)


if __name__ == "__main__":
    unittest.main()
