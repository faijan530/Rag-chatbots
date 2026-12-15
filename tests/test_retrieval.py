"""Tests for BM25, FAISS hybrid retrieval, and reciprocal rank fusion."""

import unittest

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.retrieval import HybridRetriever, reciprocal_rank_fusion
from src.vector_store import FaissVectorStore


class DeterministicEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            normalized_text = text.casefold()
            if normalized_text == "banana market report":
                vectors.append([0.0, 1.0])
            elif normalized_text == "apple orchard report":
                vectors.append([1.0, 1.0])
            elif "apple" in normalized_text:
                vectors.append([1.0, 0.0])
            else:
                vectors.append([1.0, 0.0])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if "apple" in text.casefold():
            return [0.0, 1.0]
        return [1.0, 0.0]


class RetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.documents = [
            Document(
                page_content="apple orchard report",
                metadata={"source": "orchard.txt", "page": 0},
            ),
            Document(
                page_content="banana market report",
                metadata={"source": "market.pdf", "page": 0},
            ),
            Document(
                page_content="apple banana overview",
                metadata={"source": "overview.txt", "page": 1},
            ),
            Document(
                page_content="kiwi export data",
                metadata={"source": "exports.txt", "page": 0},
            ),
        ]
        vector_store = FaissVectorStore.from_documents(
            self.documents,
            DeterministicEmbeddings(),
            embedding_model_name="test-embeddings",
        )
        self.retriever = HybridRetriever(vector_store)

    def test_bm25_returns_keyword_matches(self) -> None:
        results = self.retriever.bm25_search("apple", top_k=4)

        self.assertEqual(
            {document.metadata["source"] for document in results},
            {"orchard.txt", "overview.txt"},
        )

    def test_rrf_combines_semantic_and_keyword_rankings(self) -> None:
        semantic_first = self.retriever.vector_store.similarity_search_with_score(
            "apple",
            k=3,
        )[0][0]

        results = self.retriever.retrieve("apple", top_k=3)

        self.assertEqual(semantic_first.metadata["source"], "market.pdf")
        self.assertEqual(results[0].metadata["source"], "orchard.txt")
        self.assertEqual(len(results), 3)

    def test_retrieval_respects_top_k(self) -> None:
        self.assertEqual(len(self.retriever.retrieve("apple", top_k=1)), 1)

    def test_bm25_returns_empty_for_queries_without_word_tokens(self) -> None:
        self.assertEqual(self.retriever.bm25_search("!?...", top_k=3), [])

    def test_rrf_deduplicates_same_chunk_but_keeps_distinct_sources(self) -> None:
        first_copy = Document(
            page_content="same chunk",
            metadata={"source": "one.txt", "page": 0},
        )
        second_copy = Document(
            page_content="same chunk",
            metadata={"source": "one.txt", "page": 0},
        )
        same_text_other_source = Document(
            page_content="same chunk",
            metadata={"source": "two.txt", "page": 0},
        )

        results = reciprocal_rank_fusion(
            [[first_copy, second_copy], [second_copy, same_text_other_source]]
        )

        self.assertEqual(len(results), 2)
        self.assertEqual(
            {document.metadata["source"] for document in results},
            {"one.txt", "two.txt"},
        )

    def test_rejects_empty_query_and_non_positive_top_k(self) -> None:
        with self.assertRaisesRegex(ValueError, "query cannot be empty"):
            self.retriever.retrieve(" ")
        with self.assertRaisesRegex(ValueError, "top_k must be greater than zero"):
            self.retriever.retrieve("apple", top_k=0)

    def test_rejects_negative_rrf_constant(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            reciprocal_rank_fusion([], rrf_constant=-1)


if __name__ == "__main__":
    unittest.main()
