#!/usr/bin/env python3
"""Build local, versioned embeddings for the problem-type and error catalogs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from math_distractors.labeling.embedding_artifacts import (  # noqa: E402
    MATRIX_FILES,
    MODEL_ID,
    MODEL_REVISION,
    LocalModelEncoder,
    build_artifacts,
    load_artifacts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        help="artifact output directory (default: ROOT/data/embeddings)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="inference device; auto selects CUDA when available, otherwise CPU",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help=(
            "fail unless the pinned model revision is already in the local "
            "Hugging Face cache"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="explicitly rebuild missing, stale, or inconsistent artifacts",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    artifact_dir = args.artifact_dir or root / "data" / "embeddings"
    if not artifact_dir.is_absolute():
        artifact_dir = root / artifact_dir

    try:
        if not args.force:
            manifest = artifact_dir / "manifest.json"
            matrices = [artifact_dir / name for name in MATRIX_FILES.values()]
            if manifest.exists() or any(path.exists() for path in matrices):
                load_artifacts(
                    root,
                    artifact_dir,
                    {"model_id": MODEL_ID, "revision": MODEL_REVISION},
                )
                print(f"Reused validated embeddings in {artifact_dir}")
                return

        encoder = LocalModelEncoder(
            device=args.device,
            local_files_only=args.local_files_only,
        )
        reused = build_artifacts(root, artifact_dir, encoder, force=args.force)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    if reused:
        print(f"Reused validated embeddings in {artifact_dir}")
    else:
        print(
            f"Built local embeddings for both catalogs in {artifact_dir} "
            f"using {MODEL_ID}@{MODEL_REVISION}."
        )


if __name__ == "__main__":
    main()
