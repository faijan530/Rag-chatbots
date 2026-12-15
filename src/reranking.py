"""Optionally rerank retrieved documents with a BGE cross-encoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from langchain_core.documents import Document

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"
DEFAULT_RERANKER_MAX_LENGTH = 512


@dataclass
class RerankingResult:
    """Documents and status indicating whether BGE reranking was applied."""

    documents: list[Document]
    reranked: bool
    warning: str | None = None


class BGEReranker:
    """Use BGE when enabled; otherwise return the retrieval order unchanged."""

    def __init__(
        self,
        enabled: bool = False,
        model_name: str = DEFAULT_RERANKER_MODEL,
        max_length: int = DEFAULT_RERANKER_MAX_LENGTH,
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name cannot be empty.")
        if max_length <= 0:
            raise ValueError("max_length must be greater than zero.")

        self.enabled = enabled
        self.model_name = model_name
        self.max_length = max_length
        self._model: CrossEncoder | None = None
        self._load_error: str | None = None

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int | None = None,
    ) -> RerankingResult:
        """Rerank candidates and return a visible warning when falling back."""
        if not query.strip():
            raise ValueError("query cannot be empty.")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        original_documents = list(documents)
        if not self.enabled or not original_documents:
            return RerankingResult(
                documents=_limit_documents(original_documents, top_k),
                reranked=False,
            )

        if self._load_error is not None:
            return self._fallback(original_documents, top_k, self._load_error)

        try:
            if self._model is None:
                self._model = self._load_model()
        except (ImportError, MemoryError, OSError, RuntimeError, ValueError) as error:
            self._load_error = str(error)
            return self._fallback(original_documents, top_k, self._load_error)

        pairs = [(query, document.page_content) for document in original_documents]
        try:
            raw_scores = self._model.predict(pairs)
        except (MemoryError, OSError, RuntimeError, ValueError) as error:
            return self._fallback(original_documents, top_k, str(error))

        scores = np.asarray(raw_scores, dtype=np.float64)
        if scores.ndim == 2 and scores.shape[1] == 1:
            scores = scores[:, 0]
        if scores.ndim != 1 or scores.size != len(original_documents):
            raise ValueError("The reranker must return one score per document.")
        if not np.isfinite(scores).all():
            raise ValueError("The reranker returned non-finite scores.")

        ranked_indexes = sorted(
            range(len(original_documents)),
            key=lambda index: (-float(scores[index]), index),
        )
        ranked_documents = [original_documents[index] for index in ranked_indexes]
        return RerankingResult(
            documents=_limit_documents(ranked_documents, top_k),
            reranked=True,
        )

    def _load_model(self) -> CrossEncoder:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(
            model_name_or_path=self.model_name,
            device="cpu",
            max_length=self.max_length,
        )

    @staticmethod
    def _fallback(
        documents: list[Document],
        top_k: int | None,
        error_message: str,
    ) -> RerankingResult:
        return RerankingResult(
            documents=_limit_documents(documents, top_k),
            reranked=False,
            warning=(
                "BGE reranking was unavailable; keeping the original retrieval "
                f"order. Details: {error_message}"
            ),
        )


def _limit_documents(
    documents: list[Document],
    top_k: int | None,
) -> list[Document]:
    return documents if top_k is None else documents[:top_k]
