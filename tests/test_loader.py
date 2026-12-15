"""Tests for PDF and TXT document loading."""

import tempfile
import unittest
from pathlib import Path

from src.document_loader import DocumentLoadError, load_document


def _make_text_pdf(text: bytes) -> bytes:
    """Build a minimal one-page PDF containing a Helvetica text string."""
    content_stream = (
        b"BT /F1 12 Tf 72 720 Td (" + text + b") Tj ET"
    )
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
        ),
        (
            f"<< /Length {len(content_stream)} >>\nstream\n".encode()
            + content_stream
            + b"\nendstream"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for object_number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{object_number} 0 obj\n".encode())
        pdf.extend(body + b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode()
    )
    return bytes(pdf)


class DocumentLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.directory = Path(self.temp_dir.name)

    def test_loads_txt_with_source_metadata(self) -> None:
        path = self.directory / "notes.txt"
        path.write_text("A useful project note.", encoding="utf-8")

        documents = load_document(path)

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].page_content, "A useful project note.")
        self.assertEqual(documents[0].metadata["source"], "notes.txt")
        self.assertEqual(documents[0].metadata["file_type"], "txt")

    def test_loads_pdf_text_with_page_metadata(self) -> None:
        path = self.directory / "guide.pdf"
        path.write_bytes(_make_text_pdf(b"PDF text extraction works"))

        documents = load_document(path)

        self.assertEqual(len(documents), 1)
        self.assertIn("PDF text extraction works", documents[0].page_content)
        self.assertEqual(documents[0].metadata["source"], "guide.pdf")
        self.assertEqual(documents[0].metadata["file_type"], "pdf")
        self.assertEqual(documents[0].metadata["page"], 0)

    def test_rejects_empty_txt(self) -> None:
        path = self.directory / "empty.txt"
        path.write_text("  \n", encoding="utf-8")

        with self.assertRaisesRegex(DocumentLoadError, "is empty"):
            load_document(path)

    def test_rejects_txt_with_invalid_encoding(self) -> None:
        path = self.directory / "invalid.txt"
        path.write_bytes(b"\xff")

        with self.assertRaisesRegex(DocumentLoadError, "Could not read TXT"):
            load_document(path)

    def test_rejects_empty_pdf(self) -> None:
        path = self.directory / "empty.pdf"
        path.write_bytes(b"")

        with self.assertRaisesRegex(DocumentLoadError, "Could not read PDF"):
            load_document(path)

    def test_rejects_pdf_without_extractable_text(self) -> None:
        path = self.directory / "blank.pdf"
        path.write_bytes(_make_text_pdf(b""))

        with self.assertRaisesRegex(DocumentLoadError, "no extractable text"):
            load_document(path)

    def test_rejects_unsupported_file_type(self) -> None:
        path = self.directory / "notes.docx"
        path.write_text("Not a supported document.", encoding="utf-8")

        with self.assertRaisesRegex(DocumentLoadError, "Unsupported file type"):
            load_document(path)

    def test_rejects_missing_file(self) -> None:
        with self.assertRaisesRegex(DocumentLoadError, "does not exist"):
            load_document(self.directory / "missing.txt")


if __name__ == "__main__":
    unittest.main()
