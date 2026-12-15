"""Combine BM25 keyword search and FAISS semantic search with RRF."""

import re
from collections.abc import Sequence

from langchain_core.documents import Document
from rank_bm25 import BM25L

from src.vector_store import FaissVectorStore

DEFAULT_TOP_K = 5
DEFAULT_RRF_CONSTANT = 60


def _tokenize(text: str) -> list[str]:
    """Split text into lowercase word tokens for BM25."""
    return re.findall(r"\w+", text.casefold())


def _document_key(document: Document) -> tuple[str, str, str]:
    """Identify a chunk by its content and source location."""
    return (
        document.page_content,
        str(document.metadata.get("source", "")),
        str(document.metadata.get("page", "")),
    )


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Document]],
    rrf_constant: int = DEFAULT_RRF_CONSTANT,
) -> list[Document]:
    """Fuse ranked document lists, removing repeated chunks across rankings."""
    if rrf_constant < 0:
        raise ValueError("rrf_constant cannot be negative.")

    scores: dict[tuple[str, str, str], float] = {}
    documents_by_key: dict[tuple[str, str, str], Document] = {}

    for ranking in rankings:
        seen_in_ranking: set[tuple[str, str, str]] = set()
        for rank, document in enumerate(ranking, start=1):
            key = _document_key(document)
            if key in seen_in_ranking:
                continue
            seen_in_ranking.add(key)
            documents_by_key.setdefault(key, document)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_constant + rank)

    ranked_keys = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [documents_by_key[key] for key in ranked_keys]


class HybridRetriever:
    """Retrieve chunks with BM25 and FAISS, then combine their rankings."""

    def __init__(self, vector_store: FaissVectorStore) -> None:
        self.vector_store = vector_store
        self._bm25_documents: list[Document] = []
        tokenized_documents: list[list[str]] = []

        for document in vector_store.documents:
            tokens = _tokenize(document.page_content)
            if tokens:
                self._bm25_documents.append(document)
                tokenized_documents.append(tokens)

        self._bm25 = BM25L(tokenized_documents) if tokenized_documents else None

    def bm25_search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[Document]:
        """Return the highest-scoring keyword matches."""
        _validate_search(query, top_k)
        query_tokens = _tokenize(query)
        if not query_tokens or self._bm25 is None:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked_indexes = sorted(
            range(len(scores)),
            key=lambda index: (-float(scores[index]), index),
        )
        return [
            self._bm25_documents[index]
            for index in ranked_indexes
            if scores[index] > 0
        ][:top_k]

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        rrf_constant: int = DEFAULT_RRF_CONSTANT,
    ) -> list[Document]:
        """Fuse the top semantic and keyword results into one ranked list."""
        _validate_search(query, top_k)
        semantic_results = [
            result[0]
            for result in self.vector_store.similarity_search_with_score(
                query,
                k=top_k,
            )
        ]
        keyword_results = self.bm25_search(query, top_k=top_k)

        return reciprocal_rank_fusion(
            [semantic_results, keyword_results],
            rrf_constant=rrf_constant,
        )[:top_k]


def _validate_search(query: str, top_k: int) -> None:
    if not query.strip():
        raise ValueError("query cannot be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
