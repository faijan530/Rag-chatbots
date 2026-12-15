"""Evaluate retrieval separately from answer factuality and grounding."""

import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Mapping, Sequence

from langchain_core.documents import Document

from src.rag_pipeline import RAGResponse

DEFAULT_LOG_PATH = Path(__file__).resolve().parents[1] / "logs" / "rag_interactions.jsonl"

_REVIEW_STATUSES = {
    "supported",
    "partially_supported",
    "unsupported",
    "not_reviewed",
}
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)(\b(?:api[_ -]?key|access[_ -]?token|token|password|secret|authorization)"
    r"\b\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)
_SECRET_TOKEN = re.compile(
    r"\b(?:AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9_-]{20,}|"
    r"gh[pousr]_[A-Za-z0-9_]{20,})\b"
)
_BEARER_TOKEN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*")
_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_US_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PAYMENT_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_PHONE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}(?!\w)"
)

ReviewStatus = Literal[
    "supported",
    "partially_supported",
    "unsupported",
    "not_reviewed",
]


@dataclass(frozen=True)
class RetrievalMetrics:
    """Ranking metrics calculated from document IDs and relevance labels."""

    k: int
    precision_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float | None


@dataclass(frozen=True)
class AnswerReview:
    """Human factuality and grounding judgments, kept distinct from retrieval."""

    answer: str
    retrieved_documents: list[Document]
    sources: list[str]
    factuality_status: ReviewStatus
    grounding_status: ReviewStatus
    notes: str


def evaluate_retrieval(
    retrieved_doc_ids: Sequence[str],
    relevant_doc_ids: Sequence[str],
    k: int,
    relevance_grades: Mapping[str, int | float] | None = None,
) -> RetrievalMetrics:
    """Calculate Precision@K, Recall@K, MRR, and optional NDCG@K.

    IDs should identify source documents (for example, filenames), not chunks,
    when multiple retrieved chunks can come from the same document.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    relevant = set(relevant_doc_ids)
    if not relevant:
        raise ValueError("At least one relevant document ID is required.")

    unique_retrieved = list(dict.fromkeys(retrieved_doc_ids))
    top_k_ids = unique_retrieved[:k]
    relevant_in_top_k = sum(document_id in relevant for document_id in top_k_ids)
    precision = relevant_in_top_k / k
    recall = relevant_in_top_k / len(relevant)

    first_relevant_rank = next(
        (
            rank
            for rank, document_id in enumerate(unique_retrieved, start=1)
            if document_id in relevant
        ),
        None,
    )
    mrr = 0.0 if first_relevant_rank is None else 1.0 / first_relevant_rank
    ndcg = _calculate_ndcg(top_k_ids, relevance_grades, k)

    return RetrievalMetrics(
        k=k,
        precision_at_k=precision,
        recall_at_k=recall,
        mrr=mrr,
        ndcg_at_k=ndcg,
    )


def create_answer_review(
    response: RAGResponse,
    factuality_status: ReviewStatus = "not_reviewed",
    grounding_status: ReviewStatus = "not_reviewed",
    notes: str = "",
) -> AnswerReview:
    """Prepare separate human judgments for factuality and context grounding."""
    if factuality_status not in _REVIEW_STATUSES:
        raise ValueError(f"Invalid factuality status: {factuality_status}")
    if grounding_status not in _REVIEW_STATUSES:
        raise ValueError(f"Invalid grounding status: {grounding_status}")

    return AnswerReview(
        answer=response.answer,
        retrieved_documents=list(response.retrieved_documents),
        sources=list(response.sources),
        factuality_status=factuality_status,
        grounding_status=grounding_status,
        notes=notes,
    )


def redact_sensitive_text(text: str) -> str:
    """Redact common credential and personal-data patterns before local logging."""
    redacted = _SECRET_ASSIGNMENT.sub(r"\1[REDACTED_SECRET]", text)
    redacted = _SECRET_TOKEN.sub("[REDACTED_SECRET]", redacted)
    redacted = _BEARER_TOKEN.sub("Bearer [REDACTED_SECRET]", redacted)
    redacted = _EMAIL.sub("[REDACTED_EMAIL]", redacted)
    redacted = _US_SSN.sub("[REDACTED_SSN]", redacted)
    redacted = _PAYMENT_CARD.sub("[REDACTED_CARD]", redacted)
    return _PHONE.sub("[REDACTED_PHONE]", redacted)


def log_interaction(
    response: RAGResponse,
    log_path: str | Path = DEFAULT_LOG_PATH,
    retrieval_metrics: RetrievalMetrics | None = None,
    answer_review: AnswerReview | None = None,
) -> Path:
    """Append a redacted JSONL record without storing retrieved document text."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    record: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "query": redact_sensitive_text(response.question),
        "retrieved_sources": [
            redact_sensitive_text(source) for source in response.sources
        ],
        "generated_answer": redact_sensitive_text(response.answer),
        "reranked": response.reranked,
    }
    if retrieval_metrics is not None:
        record["retrieval_metrics"] = asdict(retrieval_metrics)
    if answer_review is not None:
        record["answer_review"] = {
            "factuality_status": answer_review.factuality_status,
            "grounding_status": answer_review.grounding_status,
            "notes": redact_sensitive_text(answer_review.notes),
        }

    with path.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def _calculate_ndcg(
    retrieved_doc_ids: Sequence[str],
    relevance_grades: Mapping[str, int | float] | None,
    k: int,
) -> float | None:
    if relevance_grades is None:
        return None
    if not relevance_grades:
        raise ValueError("relevance_grades cannot be empty.")
    if any(
        not math.isfinite(float(grade)) or grade < 0
        for grade in relevance_grades.values()
    ):
        raise ValueError("Relevance grades must be finite and non-negative.")

    actual_dcg = sum(
        (2 ** float(relevance_grades.get(document_id, 0)) - 1)
        / math.log2(rank + 1)
        for rank, document_id in enumerate(retrieved_doc_ids[:k], start=1)
    )
    ideal_grades = sorted(
        (float(grade) for grade in relevance_grades.values()),
        reverse=True,
    )[:k]
    ideal_dcg = sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(ideal_grades, start=1)
    )
    return actual_dcg / ideal_dcg if ideal_dcg else None
