"""Tests for grounded answer generation and source attribution."""

import unittest
from typing import Any
from unittest.mock import patch

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from src.rag_pipeline import NOT_AVAILABLE_ANSWER, RAGPipeline
from src.reranking import BGEReranker
from src.retrieval import HybridRetriever
from src.vector_store import FaissVectorStore


class DeterministicEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0] if text else [0.0, 1.0]


class FakeChatModel(BaseChatModel):
    answer: str
    _calls: int = PrivateAttr(default=0)
    _last_messages: list[BaseMessage] = PrivateAttr(default_factory=list)

    @property
    def call_count(self) -> int:
        return self._calls

    @property
    def last_messages(self) -> list[BaseMessage]:
        return self._last_messages

    @property
    def _llm_type(self) -> str:
        return "fake-chat-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        self._calls += 1
        self._last_messages = messages
        return ChatResult(
            generations=[
                ChatGeneration(message=AIMessage(content=self.answer))
            ]
        )


class RAGPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.documents = [
            Document(
                page_content="The report says revenue increased by 10 percent.",
                metadata={"source": "annual-report.pdf", "page": 2},
            ),
            Document(
                page_content="The office is located in Toronto.",
                metadata={"source": "company-notes.txt"},
            ),
        ]
        vector_store = FaissVectorStore.from_documents(
            self.documents,
            DeterministicEmbeddings(),
            embedding_model_name="test-embeddings",
        )
        self.retriever = HybridRetriever(vector_store)
        self.chat_model = FakeChatModel(answer="Revenue increased by 10 percent.")
        self.pipeline = RAGPipeline(self.retriever, self.chat_model, top_k=2)

    def test_answers_from_retrieved_context_and_adds_source_filename(self) -> None:
        with patch.object(self.retriever, "retrieve", return_value=[self.documents[0]]):
            response = self.pipeline.ask("What happened to revenue?")

        prompt_text = "\n".join(str(message.content) for message in self.chat_model.last_messages)
        self.assertIn("The report says revenue increased by 10 percent.", prompt_text)
        self.assertNotIn("The office is located in Toronto.", prompt_text)
        self.assertIn("annual-report.pdf", response.answer)
        self.assertEqual(response.sources, ["annual-report.pdf"])
        self.assertFalse(response.reranked)

    def test_no_retrieved_documents_abstains_without_calling_gemini(self) -> None:
        with patch.object(self.retriever, "retrieve", return_value=[]):
            response = self.pipeline.ask("Question with no evidence?")

        self.assertEqual(response.answer, NOT_AVAILABLE_ANSWER)
        self.assertEqual(response.sources, [])
        self.assertEqual(self.chat_model.call_count, 0)

    def test_reranker_warning_is_available_to_the_caller(self) -> None:
        reranker = BGEReranker(enabled=True)
        pipeline = RAGPipeline(self.retriever, self.chat_model, reranker=reranker)

        with (
            patch.object(self.retriever, "retrieve", return_value=[self.documents[0]]),
            patch.object(
                reranker,
                "_load_model",
                side_effect=OSError("model files unavailable"),
            ),
        ):
            response = pipeline.ask("What happened to revenue?")

        self.assertIn("model files unavailable", response.warning or "")
        self.assertFalse(response.reranked)
        self.assertEqual(response.retrieved_documents, [self.documents[0]])

    def test_empty_model_response_is_an_explicit_error(self) -> None:
        empty_model = FakeChatModel(answer="")
        pipeline = RAGPipeline(self.retriever, empty_model)

        with patch.object(self.retriever, "retrieve", return_value=[self.documents[0]]):
            with self.assertRaisesRegex(RuntimeError, "empty text response"):
                pipeline.ask("What happened to revenue?")

    def test_rejects_empty_question_and_invalid_top_k(self) -> None:
        with self.assertRaisesRegex(ValueError, "question cannot be empty"):
            self.pipeline.ask(" ")
        with self.assertRaisesRegex(ValueError, "top_k must be greater than zero"):
            RAGPipeline(self.retriever, self.chat_model, top_k=0)


if __name__ == "__main__":
    unittest.main()
