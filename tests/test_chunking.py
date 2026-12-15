"""Tests for configurable recursive document chunking."""

import unittest

from langchain_core.documents import Document

from src.chunking import chunk_documents


class ChunkingTests(unittest.TestCase):
    def test_splits_text_and_preserves_metadata(self) -> None:
        source = Document(
            page_content="abcdefghijklmnopqrstuv",
            metadata={"source": "notes.txt", "file_type": "txt"},
        )

        chunks = chunk_documents([source], chunk_size=10, chunk_overlap=2)

        self.assertEqual(
            [chunk.page_content for chunk in chunks],
            ["abcdefghij", "ijklmnopqr", "qrstuv"],
        )
        self.assertTrue(all(chunk.metadata == source.metadata for chunk in chunks))

    def test_ignores_empty_documents_and_returns_no_empty_chunks(self) -> None:
        documents = [
            Document(page_content=" \n\t", metadata={"source": "blank.txt"}),
            Document(page_content="some text", metadata={"source": "notes.txt"}),
        ]

        chunks = chunk_documents(documents, chunk_size=4, chunk_overlap=1)

        self.assertTrue(chunks)
        self.assertTrue(all(chunk.page_content.strip() for chunk in chunks))
        self.assertTrue(all(chunk.metadata["source"] == "notes.txt" for chunk in chunks))

    def test_empty_input_returns_no_chunks(self) -> None:
        self.assertEqual(chunk_documents([]), [])

    def test_rejects_non_positive_chunk_size(self) -> None:
        document = Document(page_content="text")

        for chunk_size in (0, -1):
            with self.subTest(chunk_size=chunk_size):
                with self.assertRaisesRegex(ValueError, "greater than zero"):
                    chunk_documents([document], chunk_size=chunk_size)

    def test_rejects_negative_overlap(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            chunk_documents([Document(page_content="text")], chunk_overlap=-1)

    def test_rejects_overlap_equal_to_or_larger_than_chunk_size(self) -> None:
        document = Document(page_content="text")

        for chunk_overlap in (5, 6):
            with self.subTest(chunk_overlap=chunk_overlap):
                with self.assertRaisesRegex(ValueError, "smaller than chunk_size"):
                    chunk_documents(
                        [document],
                        chunk_size=5,
                        chunk_overlap=chunk_overlap,
                    )


if __name__ == "__main__":
    unittest.main()
