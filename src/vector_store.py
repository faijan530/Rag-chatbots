"""Build and persist a FAISS index with its LangChain documents."""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.embeddings import DEFAULT_EMBEDDING_MODEL

_INDEX_FILENAME = "index.faiss"
_DOCUMENTS_FILENAME = "documents.json"
_FORMAT_VERSION = 1


@dataclass
class FaissVectorStore:
    """A FAISS index whose row positions map to stored LangChain documents."""

    index: faiss.Index
    documents: list[Document]
    embedding_model: Embeddings
    embedding_model_name: str

    @classmethod
    def from_documents(
        cls,
        documents: Iterable[Document],
        embedding_model: Embeddings,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    ) -> "FaissVectorStore":
        """Embed non-empty documents and create a cosine-similarity FAISS index."""
        if not embedding_model_name.strip():
            raise ValueError("embedding_model_name cannot be empty.")

        stored_documents = [
            document for document in documents if document.page_content.strip()
        ]
        if not stored_documents:
            raise ValueError("At least one non-empty document is required.")

        vectors = np.asarray(
            embedding_model.embed_documents(
                [document.page_content for document in stored_documents]
            ),
            dtype=np.float32,
        )
        if (
            vectors.ndim != 2
            or vectors.shape[0] != len(stored_documents)
            or vectors.shape[1] == 0
        ):
            raise ValueError("The embedding model returned an invalid vector shape.")
        if not np.isfinite(vectors).all():
            raise ValueError("The embedding model returned non-finite values.")
        if np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("The embedding model returned a zero-length vector.")

        vectors = np.ascontiguousarray(vectors)
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        return cls(
            index=index,
            documents=stored_documents,
            embedding_model=embedding_model,
            embedding_model_name=embedding_model_name,
        )

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
    ) -> list[tuple[Document, float]]:
        """Return the top matching documents and their cosine similarity scores."""
        if not query.strip():
            raise ValueError("query cannot be empty.")
        if k <= 0:
            raise ValueError("k must be greater than zero.")

        query_vector = np.asarray(
            self.embedding_model.embed_query(query),
            dtype=np.float32,
        )
        if query_vector.ndim != 1 or query_vector.shape[0] != self.index.d:
            raise ValueError("The query embedding dimension does not match the index.")
        if not np.isfinite(query_vector).all():
            raise ValueError("The embedding model returned non-finite query values.")
        if np.linalg.norm(query_vector) == 0:
            raise ValueError("The embedding model returned a zero-length query vector.")

        query_vector = np.ascontiguousarray(query_vector.reshape(1, -1))
        faiss.normalize_L2(query_vector)
        scores, document_ids = self.index.search(
            query_vector,
            min(k, len(self.documents)),
        )

        return [
            (self.documents[int(document_id)], float(score))
            for score, document_id in zip(scores[0], document_ids[0])
            if document_id >= 0
        ]

    def save_local(self, directory: str | Path) -> None:
        """Save the FAISS index and its document mapping as local files."""
        if self.index.ntotal != len(self.documents):
            raise ValueError("FAISS index rows do not match the document mapping.")

        folder = Path(directory)
        folder.mkdir(parents=True, exist_ok=True)
        manifest = {
            "format_version": _FORMAT_VERSION,
            "embedding_model": self.embedding_model_name,
            "dimension": self.index.d,
            "documents": [
                {
                    "page_content": document.page_content,
                    "metadata": document.metadata,
                }
                for document in self.documents
            ],
        }
        manifest_json = json.dumps(manifest, ensure_ascii=False)

        faiss.write_index(self.index, str(folder / _INDEX_FILENAME))
        (folder / _DOCUMENTS_FILENAME).write_text(
            manifest_json,
            encoding="utf-8",
        )

    @classmethod
    def load_local(
        cls,
        directory: str | Path,
        embedding_model: Embeddings,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    ) -> "FaissVectorStore":
        """Load a locally saved index and verify its document mapping."""
        folder = Path(directory)
        try:
            manifest = json.loads(
                (folder / _DOCUMENTS_FILENAME).read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not read FAISS document mapping: {error}") from error

        if not isinstance(manifest, dict):
            raise ValueError("FAISS document mapping must be a JSON object.")
        if manifest.get("format_version") != _FORMAT_VERSION:
            raise ValueError("Unsupported FAISS document mapping format.")
        if manifest.get("embedding_model") != embedding_model_name:
            raise ValueError(
                "The embedding model does not match the model used to build this index."
            )
        records = manifest.get("documents")
        if not isinstance(records, list):
            raise ValueError("FAISS document mapping must contain a documents list.")

        documents = []
        for record in records:
            if not isinstance(record, dict):
                raise ValueError("FAISS document entries must be JSON objects.")
            page_content = record.get("page_content")
            metadata = record.get("metadata")
            if not isinstance(page_content, str) or not isinstance(metadata, dict):
                raise ValueError("FAISS document entries have invalid content or metadata.")
            documents.append(Document(page_content=page_content, metadata=metadata))

        try:
            index = faiss.read_index(str(folder / _INDEX_FILENAME))
        except (OSError, RuntimeError) as error:
            raise ValueError(f"Could not read FAISS index: {error}") from error

        if (
            index.ntotal != len(documents)
            or manifest.get("dimension") != index.d
        ):
            raise ValueError("FAISS index dimensions or rows do not match its mapping.")

        return cls(
            index=index,
            documents=documents,
            embedding_model=embedding_model,
            embedding_model_name=embedding_model_name,
        )
