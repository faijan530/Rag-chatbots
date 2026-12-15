"""Load supported PDF and TXT files as LangChain documents."""

from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PdfReadError


class DocumentLoadError(Exception):
    """Raised when a document cannot be read or contains no extractable text."""


def load_document(file_path: str | Path) -> list[Document]:
    """Load one PDF or UTF-8 TXT file and return documents with source metadata.

    PDFs produce one document per non-empty page. TXT files produce one
    document for the whole file.
    """
    path = Path(file_path)
    extension = path.suffix.casefold()

    if extension not in {".pdf", ".txt"}:
        raise DocumentLoadError(
            f"Unsupported file type for '{path.name}'. Choose a PDF or TXT file."
        )
    if not path.is_file():
        raise DocumentLoadError(f"File does not exist or is not a file: '{path.name}'.")

    if extension == ".pdf":
        return _load_pdf(path)
    return _load_text(path)


def _load_pdf(path: Path) -> list[Document]:
    """Extract text from each non-empty page in a PDF."""
    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise DocumentLoadError(
                f"PDF '{path.name}' is encrypted and cannot be read without a password."
            )

        documents = []
        for page_number, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text and page_text.strip():
                documents.append(
                    Document(
                        page_content=page_text,
                        metadata={
                            "source": path.name,
                            "file_type": "pdf",
                            "page": page_number,
                        },
                    )
                )
    except (OSError, PdfReadError) as error:
        raise DocumentLoadError(
            f"Could not read PDF '{path.name}': {error}"
        ) from error

    if not documents:
        raise DocumentLoadError(
            f"PDF '{path.name}' contains no extractable text."
        )
    return documents


def _load_text(path: Path) -> list[Document]:
    """Read one UTF-8 text file into a LangChain document."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as error:
        raise DocumentLoadError(
            f"Could not read TXT file '{path.name}': {error}"
        ) from error

    if not text.strip():
        raise DocumentLoadError(f"TXT file '{path.name}' is empty.")

    return [
        Document(
            page_content=text,
            metadata={"source": path.name, "file_type": "txt"},
        )
    ]
