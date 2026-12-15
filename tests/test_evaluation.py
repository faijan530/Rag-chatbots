"""Tests for retrieval metrics, manual answer review, and private logging."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document

from src.evaluation import (
    AnswerReview,
    create_answer_review,
    evaluate_retrieval,
    log_interaction,
    redact_sensitive_text,
)
from src.rag_pipeline import RAGResponse


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.document = Document(
            page_content="Private source text must not be written to logs.",
            metadata={"source": "report.pdf", "page": 1},
        )
        self.response = RAGResponse(
            question="What was the result?",
            answer="The result is documented.",
            sources=["report.pdf"],
            retrieved_documents=[self.document],
            reranked=False,
        )

    def test_calculates_retrieval_metrics_at_k(self) -> None:
        metrics = evaluate_retrieval(
            ["doc-a", "doc-b", "doc-c"],
            ["doc-b", "doc-c"],
            k=2,
            relevance_grades={"doc-a": 0, "doc-b": 3, "doc-c": 1},
        )

        self.assertEqual(metrics.precision_at_k, 0.5)
        self.assertEqual(metrics.recall_at_k, 0.5)
        self.assertEqual(metrics.mrr, 0.5)
        expected_ndcg = (7 / math.log2(3)) / (7 + 1 / math.log2(3))
        self.assertAlmostEqual(metrics.ndcg_at_k or 0.0, expected_ndcg)

    def test_deduplicates_retrieved_ids_and_skips_ndcg_without_grades(self) -> None:
        metrics = evaluate_retrieval(
            ["doc-a", "doc-a", "doc-b"],
            ["doc-b"],
            k=2,
        )

        self.assertEqual(metrics.precision_at_k, 0.5)
        self.assertEqual(metrics.recall_at_k, 1.0)
        self.assertEqual(metrics.mrr, 0.5)
        self.assertIsNone(metrics.ndcg_at_k)

    def test_rejects_invalid_retrieval_metric_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "k must be greater than zero"):
            evaluate_retrieval(["doc-a"], ["doc-a"], k=0)
        with self.assertRaisesRegex(ValueError, "relevant document ID"):
            evaluate_retrieval(["doc-a"], [], k=1)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            evaluate_retrieval(
                ["doc-a"],
                ["doc-a"],
                k=1,
                relevance_grades={"doc-a": -1},
            )

    def test_manual_review_keeps_factuality_and_grounding_separate(self) -> None:
        review = create_answer_review(
            self.response,
            factuality_status="supported",
            grounding_status="partially_supported",
            notes="The source supports the main claim.",
        )

        self.assertIsInstance(review, AnswerReview)
        self.assertEqual(review.factuality_status, "supported")
        self.assertEqual(review.grounding_status, "partially_supported")
        self.assertEqual(review.retrieved_documents, [self.document])

    def test_rejects_invalid_manual_review_status(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid grounding status"):
            create_answer_review(self.response, grounding_status="unknown")

    def test_redacts_common_credentials_and_personal_data(self) -> None:
        text = (
            "api_key=AIzaSyTestKey123456789012345 "
            "password='two word phrase' email=user@example.com "
            "phone=+1 415-555-0132 ssn=123-45-6789 "
            "card=4111 1111 1111 1111"
        )

        redacted = redact_sensitive_text(text)

        self.assertNotIn("AIzaSyTestKey123456789012345", redacted)
        self.assertNotIn("two word phrase", redacted)
        self.assertNotIn("user@example.com", redacted)
        self.assertNotIn("415-555-0132", redacted)
        self.assertNotIn("123-45-6789", redacted)
        self.assertNotIn("4111 1111 1111 1111", redacted)
        self.assertIn("[REDACTED_SECRET]", redacted)
        self.assertIn("[REDACTED_EMAIL]", redacted)
        self.assertIn("[REDACTED_PHONE]", redacted)
        self.assertIn("[REDACTED_SSN]", redacted)
        self.assertIn("[REDACTED_CARD]", redacted)

    def test_logs_redacted_query_answer_sources_and_metrics_only(self) -> None:
        response = RAGResponse(
            question="Contact user@example.com with api_key=AIzaSyTestKey123456789012345",
            answer="Call 415-555-0132 for the result.",
            sources=["report.pdf"],
            retrieved_documents=[self.document],
            reranked=True,
        )
        metrics = evaluate_retrieval(["report.pdf"], ["report.pdf"], k=1)
        review = create_answer_review(
            response,
            factuality_status="supported",
            grounding_status="supported",
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            log_path = Path(temporary_directory) / "logs" / "events.jsonl"
            returned_path = log_interaction(
                response,
                log_path,
                retrieval_metrics=metrics,
                answer_review=review,
            )
            record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])

        self.assertEqual(returned_path, log_path)
        self.assertIn("[REDACTED_EMAIL]", record["query"])
        self.assertIn("[REDACTED_SECRET]", record["query"])
        self.assertIn("[REDACTED_PHONE]", record["generated_answer"])
        self.assertEqual(record["retrieved_sources"], ["report.pdf"])
        self.assertEqual(record["retrieval_metrics"]["precision_at_k"], 1.0)
        self.assertEqual(record["answer_review"]["grounding_status"], "supported")
        self.assertNotIn(self.document.page_content, json.dumps(record))
        self.assertNotIn("AIzaSyTestKey123456789012345", json.dumps(record))

    def test_appends_one_json_record_per_log_call(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            log_path = Path(temporary_directory) / "events.jsonl"
            log_interaction(self.response, log_path)
            log_interaction(self.response, log_path)

            lines = log_path.read_text(encoding="utf-8").splitlines()

        self.assertEqual(len(lines), 2)
        self.assertTrue(all(isinstance(json.loads(line), dict) for line in lines))


if __name__ == "__main__":
    unittest.main()
