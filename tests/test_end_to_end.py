"""Offline integration test for the local document-to-answer flow."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from langchain_core.embeddings import Embeddings

from src.chunking import chunk_documents
from src.document_loader import load_document
from src.rag_pipeline import RAGPipeline
from src.retrieval import HybridRetriever
from src.vector_store import FaissVectorStore


class FixtureEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        normalized = text.casefold()
        return [
            float("blue" in normalized),
            float("widget" in normalized),
        ]


class OfflineEndToEndTests(unittest.TestCase):
    def test_txt_document_reaches_grounded_answer_with_source(self) -> None:
        embedding_model = FixtureEmbeddings()
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_path = root / "guide.txt"
            source_path.write_text(
                "The Acme field guide says each kit contains 42 blue widgets.",
                encoding="utf-8",
            )

            loaded_documents = load_document(source_path)
            chunks = chunk_documents(
                loaded_documents,
                chunk_size=200,
                chunk_overlap=20,
            )
            vector_store = FaissVectorStore.from_documents(
                chunks,
                embedding_model,
                embedding_model_name="fixture-embeddings",
            )
            index_path = root / "vectorstore"
            vector_store.save_local(index_path)
            restored_store = FaissVectorStore.load_local(
                index_path,
                embedding_model,
                embedding_model_name="fixture-embeddings",
            )

            chat_model = Mock()
            chat_model.invoke.return_value = SimpleNamespace(
                content="Each kit contains 42 blue widgets."
            )
            pipeline = RAGPipeline(
                HybridRetriever(restored_store),
                chat_model,
                top_k=2,
            )
            response = pipeline.ask("How many blue widgets are in each kit?")

        self.assertIn("42 blue widgets", response.answer)
        self.assertEqual(response.sources, ["guide.txt"])
        self.assertIn("guide.txt", response.answer)
        prompt = chat_model.invoke.call_args.args[0].to_string()
        self.assertIn("42 blue widgets", prompt)
        self.assertIn("guide.txt", prompt)


if __name__ == "__main__":
    unittest.main()
