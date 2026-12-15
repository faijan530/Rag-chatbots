"""Tests for FAISS indexing, search, and persistence."""

import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.vector_store import FaissVectorStore


class DeterministicEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        if "alpha" in text.casefold():
            return [1.0, 0.0]
        return [0.0, 1.0]


class FaissVectorStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.embedding_model = DeterministicEmbeddings()
        self.documents = [
            Document(
                page_content="alpha information",
                metadata={"source": "alpha.txt", "page": 2},
            ),
            Document(
                page_content="beta information",
                metadata={"source": "beta.pdf", "page": 0},
            ),
        ]
        self.store = FaissVectorStore.from_documents(
            self.documents,
            self.embedding_model,
            embedding_model_name="test-embeddings",
        )

    def test_search_returns_matching_document_and_metadata(self) -> None:
        results = self.store.similarity_search_with_score("alpha question", k=2)

        self.assertEqual(results[0][0].page_content, "alpha information")
        self.assertEqual(results[0][0].metadata, self.documents[0].metadata)
        self.assertAlmostEqual(results[0][1], 1.0)

    def test_search_limits_results_to_k(self) -> None:
        results = self.store.similarity_search_with_score("alpha question", k=1)

        self.assertEqual(len(results), 1)

    def test_save_and_load_preserve_index_document_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            self.store.save_local(temporary_directory)

            loaded_store = FaissVectorStore.load_local(
                temporary_directory,
                self.embedding_model,
                embedding_model_name="test-embeddings",
            )
            results = loaded_store.similarity_search_with_score("beta question", k=2)

        self.assertEqual(results[0][0].page_content, "beta information")
        self.assertEqual(results[0][0].metadata, self.documents[1].metadata)

    def test_saves_index_and_json_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            self.store.save_local(temporary_directory)

            saved_files = {path.name for path in Path(temporary_directory).iterdir()}

        self.assertEqual(saved_files, {"index.faiss", "documents.json"})

    def test_rejects_empty_document_collection(self) -> None:
        with self.assertRaisesRegex(ValueError, "At least one non-empty document"):
            FaissVectorStore.from_documents([], self.embedding_model)

    def test_ignores_blank_documents_without_breaking_mapping(self) -> None:
        store = FaissVectorStore.from_documents(
            [
                Document(page_content=" \n", metadata={"source": "blank.txt"}),
                self.documents[0],
            ],
            self.embedding_model,
            embedding_model_name="test-embeddings",
        )

        results = store.similarity_search_with_score("alpha", k=1)

        self.assertEqual(len(store.documents), 1)
        self.assertEqual(results[0][0].metadata, self.documents[0].metadata)

    def test_rejects_model_name_mismatch_when_loading(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            self.store.save_local(temporary_directory)

            with self.assertRaisesRegex(ValueError, "does not match"):
                FaissVectorStore.load_local(
                    temporary_directory,
                    self.embedding_model,
                    embedding_model_name="different-model",
                )

    def test_rejects_empty_query_and_non_positive_k(self) -> None:
        with self.assertRaisesRegex(ValueError, "query cannot be empty"):
            self.store.similarity_search_with_score(" ")
        with self.assertRaisesRegex(ValueError, "k must be greater than zero"):
            self.store.similarity_search_with_score("alpha", k=0)


if __name__ == "__main__":
    unittest.main()
