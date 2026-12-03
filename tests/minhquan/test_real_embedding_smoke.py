import os
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from math_distractors.labeling.embedding_artifacts import LocalModelEncoder, encode_query


@unittest.skipUnless(
    os.environ.get("MATHDISTRACT_REAL_MODEL_SMOKE") == "1",
    "set MATHDISTRACT_REAL_MODEL_SMOKE=1 to run the cached real-model smoke test",
)
class RealModelSmokeTests(unittest.TestCase):
    def test_pinned_model_encodes_vietnamese_math_locally(self):
        encoder = LocalModelEncoder(device="auto", local_files_only=True)
        vector = encode_query(
            encoder,
            "Giải phương trình 2x + 3 = 7; trừ 3 ở hai vế.",
        )
        self.assertEqual(vector.shape, (384,))
        self.assertTrue(np.isfinite(vector).all())
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
