"""Tests for optional BGE document reranking."""

import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from src.reranking import BGEReranker, RerankingResult


class FakeCrossEncoder:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.pairs: list[tuple[str, str]] | None = None

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.pairs = pairs
        return self.scores


class FailingCrossEncoder:
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        raise RuntimeError(f"inference failed for {len(pairs)} pairs")


class RerankingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.documents = [
            Document(
                page_content="first candidate",
                metadata={"source": "first.txt"},
            ),
            Document(
                page_content="second candidate",
                metadata={"source": "second.pdf", "page": 2},
            ),
        ]

    def test_is_disabled_by_default_and_preserves_input_order(self) -> None:
        reranker = BGEReranker()

        with patch.object(reranker, "_load_model") as load_model:
            result = reranker.rerank("question", self.documents)

        self.assertEqual(result, RerankingResult(self.documents, reranked=False))
        load_model.assert_not_called()

    def test_reranks_by_score_and_preserves_metadata(self) -> None:
        reranker = BGEReranker(enabled=True, model_name="test-reranker")
        model = FakeCrossEncoder([0.1, 0.9])

        with patch.object(reranker, "_load_model", return_value=model):
            result = reranker.rerank("question", self.documents, top_k=1)

        self.assertTrue(result.reranked)
        self.assertIsNone(result.warning)
        self.assertEqual(len(result.documents), 1)
        self.assertEqual(result.documents[0].metadata, self.documents[1].metadata)
        self.assertEqual(
            model.pairs,
            [
                ("question", "first candidate"),
                ("question", "second candidate"),
            ],
        )

    def test_model_load_failure_returns_order_with_visible_warning(self) -> None:
        reranker = BGEReranker(enabled=True)

        with patch.object(
            reranker,
            "_load_model",
            side_effect=OSError("model files unavailable"),
        ) as load_model:
            first_result = reranker.rerank("question", self.documents)
            second_result = reranker.rerank("question", self.documents)

        self.assertFalse(first_result.reranked)
        self.assertEqual(first_result.documents, self.documents)
        self.assertIn("model files unavailable", first_result.warning or "")
        self.assertEqual(second_result.warning, first_result.warning)
        load_model.assert_called_once()

    def test_prediction_failure_returns_order_with_visible_warning(self) -> None:
        reranker = BGEReranker(enabled=True)
        model = FailingCrossEncoder()

        with patch.object(reranker, "_load_model", return_value=model):
            result = reranker.rerank("question", self.documents)

        self.assertFalse(result.reranked)
        self.assertEqual(result.documents, self.documents)
        self.assertIn("inference failed", result.warning or "")

    def test_rejects_invalid_score_count(self) -> None:
        reranker = BGEReranker(enabled=True)
        model = FakeCrossEncoder([0.5])

        with patch.object(reranker, "_load_model", return_value=model):
            with self.assertRaisesRegex(ValueError, "one score per document"):
                reranker.rerank("question", self.documents)

    def test_rejects_empty_query_and_non_positive_top_k(self) -> None:
        reranker = BGEReranker()

        with self.assertRaisesRegex(ValueError, "query cannot be empty"):
            reranker.rerank(" ", self.documents)
        with self.assertRaisesRegex(ValueError, "top_k must be greater than zero"):
            reranker.rerank("question", self.documents, top_k=0)

    def test_rejects_invalid_model_configuration(self) -> None:
        with self.assertRaisesRegex(ValueError, "model_name cannot be empty"):
            BGEReranker(enabled=True, model_name=" ")
        with self.assertRaisesRegex(ValueError, "max_length must be greater than zero"):
            BGEReranker(enabled=True, max_length=0)


if __name__ == "__main__":
    unittest.main()
