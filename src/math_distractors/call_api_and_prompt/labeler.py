"""Adapter that runs the local embedding labelers with one shared encoder.

``labeling.label_error`` builds a new ``LocalModelEncoder`` on every call when
no encoder is passed, which reloads the model weights each time. This adapter
creates the encoder once and reuses it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from ..labeling import LabelMatch
    from ..labeling.embedding_artifacts import Encoder


class Labeler(Protocol):
    def problem_type(self, question: str) -> LabelMatch: ...

    def error(
        self, incorrect_step: str, *, context: str, problem_type_id: str
    ) -> LabelMatch: ...


class EmbeddingLabeler:
    """Label problem types and errors with the cached local embeddings."""

    def __init__(
        self,
        *,
        encoder: Encoder | None = None,
        root: Path | None = None,
        device: str = "auto",
        local_files_only: bool = False,
    ) -> None:
        self._encoder = encoder
        self._root = root
        self._device = device
        self._local_files_only = local_files_only

    @property
    def encoder(self) -> Encoder:
        if self._encoder is None:
            from ..labeling.embedding_artifacts import LocalModelEncoder

            self._encoder = LocalModelEncoder(
                device=self._device, local_files_only=self._local_files_only
            )
        return self._encoder

    def _root_kwargs(self) -> dict[str, Path]:
        return {} if self._root is None else {"root": self._root}

    def problem_type(self, question: str) -> LabelMatch:
        from ..labeling import label_problem_type

        return label_problem_type(question, encoder=self.encoder, **self._root_kwargs())

    def problem_type_candidates(self, question: str, *, k: int = 3) -> list[LabelMatch]:
        from ..labeling import label_problem_type_candidates

        return label_problem_type_candidates(
            question, k=k, encoder=self.encoder, **self._root_kwargs()
        )

    def error(
        self, incorrect_step: str, *, context: str, problem_type_id: str
    ) -> LabelMatch:
        from ..labeling import label_error

        return label_error(
            incorrect_step,
            context=context,
            problem_type_id=problem_type_id,
            encoder=self.encoder,
            **self._root_kwargs(),
        )
