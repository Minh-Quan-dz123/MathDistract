#!/usr/bin/env python3
"""Explicitly download the pinned local problem-type cross-encoder."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from math_distractors.labeling.cross_encoder import (  # noqa: E402
    CROSS_ENCODER_MODEL_ID,
    CROSS_ENCODER_REVISION,
    download_cross_encoder_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir", type=Path, help="optional Hugging Face cache directory"
    )
    args = parser.parse_args()
    try:
        snapshot = download_cross_encoder_model(args.cache_dir)
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f"Error downloading cross-encoder: {exc}\n")
    print(
        f"Downloaded {CROSS_ENCODER_MODEL_ID}@{CROSS_ENCODER_REVISION} to {snapshot}."
    )


if __name__ == "__main__":
    main()
