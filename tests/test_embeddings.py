"""Tests for configuring the Hugging Face embedding model."""

import unittest
from unittest.mock import patch

from src.embeddings import DEFAULT_EMBEDDING_MODEL, create_embedding_model


class EmbeddingModelTests(unittest.TestCase):
    @patch("src.embeddings.HuggingFaceEmbeddings")
    def test_creates_cpu_normalized_embeddings(
        self,
        embeddings_class: unittest.mock.MagicMock,
    ) -> None:
        model = create_embedding_model()

        embeddings_class.assert_called_once_with(
            model=DEFAULT_EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.assertIs(model, embeddings_class.return_value)

    def test_rejects_empty_model_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            create_embedding_model(" ")


if __name__ == "__main__":
    unittest.main()
