"""Optional local cross-encoder reranking for problem-type candidates."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

CROSS_ENCODER_MODEL_ID = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
CROSS_ENCODER_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
CROSS_ENCODER_MAX_LENGTH = 256
CROSS_ENCODER_BATCH_SIZE = 4


class Reranker(Protocol):
    def score(self, pairs: list[tuple[str, str]]) -> np.ndarray: ...


class CrossEncoderReranker:
    """Sentence-Transformers cross-encoder that only loads cached weights."""

    def __init__(
        self,
        *,
        device: str = "auto",
        local_files_only: bool = True,
        batch_size: int = CROSS_ENCODER_BATCH_SIZE,
        max_length: int = CROSS_ENCODER_MAX_LENGTH,
    ) -> None:
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer")
        if (
            isinstance(max_length, bool)
            or not isinstance(max_length, int)
            or max_length < 1
        ):
            raise ValueError("max_length must be a positive integer")
        try:
            import torch
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "Cross-encoder reranking requires sentence-transformers and torch; "
                "install requirements-embeddings.txt"
            ) from exc

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.batch_size = batch_size
        try:
            self._model = CrossEncoder(
                CROSS_ENCODER_MODEL_ID,
                revision=CROSS_ENCODER_REVISION,
                device=device,
                max_length=max_length,
                local_files_only=local_files_only,
            )
        except OSError as exc:
            if local_files_only:
                raise RuntimeError(
                    f"Cross-encoder {CROSS_ENCODER_MODEL_ID}@{CROSS_ENCODER_REVISION} "
                    "is not available in the local Hugging Face cache. Run "
                    "`python scripts/download_cross_encoder.py` explicitly first."
                ) from exc
            raise

    def score(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """Return one relevance score for each query/candidate text pair."""
        if not isinstance(pairs, list) or not pairs:
            raise ValueError("reranker pairs must be a non-empty list")
        for index, pair in enumerate(pairs):
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or any(
                    not isinstance(value, str) or not value.strip() for value in pair
                )
            ):
                raise ValueError(
                    f"reranker pair {index} must contain two non-empty strings"
                )
        scores = np.asarray(
            self._model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            ),
            dtype=np.float64,
        )
        if scores.ndim == 2 and scores.shape == (len(pairs), 1):
            scores = scores[:, 0]
        if (
            scores.ndim != 1
            or scores.shape[0] != len(pairs)
            or not np.isfinite(scores).all()
        ):
            raise ValueError("cross-encoder returned invalid scores")
        return scores


def download_cross_encoder_model(cache_dir: Path | None = None) -> Path:
    """Explicitly download the pinned model snapshot to the local HF cache."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "Downloading the cross-encoder requires huggingface-hub; "
            "install requirements-embeddings.txt"
        ) from exc
    return Path(
        snapshot_download(
            repo_id=CROSS_ENCODER_MODEL_ID,
            revision=CROSS_ENCODER_REVISION,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "sentencepiece.bpe.model",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ],
        )
    )
