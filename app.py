"""Streamlit interface for the Advanced RAG System."""

import hashlib
from pathlib import Path

import streamlit as st
from google.genai.errors import APIError
from langchain_core.documents import Document

from src.chunking import chunk_documents
from src.document_loader import DocumentLoadError, load_document
from src.embeddings import create_embedding_model
from src.evaluation import log_interaction, redact_sensitive_text
from src.gemini import create_gemini_chat_model
from src.rag_pipeline import RAGPipeline
from src.reranking import BGEReranker, DEFAULT_RERANKER_MODEL
from src.retrieval import DEFAULT_TOP_K, HybridRetriever
from src.vector_store import FaissVectorStore

PROJECT_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = PROJECT_DIR / "documents"
VECTORSTORE_DIR = PROJECT_DIR / "vectorstore"
SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def _list_document_paths() -> list[Path]:
    if not DOCUMENTS_DIR.exists():
        return []
    return sorted(
        path
        for path in DOCUMENTS_DIR.iterdir()
        if path.is_file() and path.suffix.casefold() in SUPPORTED_EXTENSIONS
    )


def _save_uploaded_file(uploaded_file) -> Path:
    filename = Path(uploaded_file.name).name
    suffix = Path(filename).suffix.casefold()
    if not filename or suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("Only PDF and TXT documents can be uploaded.")

    content = uploaded_file.getvalue()
    target_path = DOCUMENTS_DIR / filename
    if target_path.exists() and target_path.read_bytes() != content:
        digest = hashlib.sha256(content).hexdigest()[:10]
        target_path = target_path.with_name(
            f"{target_path.stem}_{digest}{target_path.suffix}"
        )
        if target_path.exists() and target_path.read_bytes() != content:
            raise OSError(f"Could not choose a unique name for '{filename}'.")
    if not target_path.exists():
        target_path.write_bytes(content)
    return target_path


def _process_documents(
    uploaded_files,
    chunk_size: int,
    chunk_overlap: int,
    status,
) -> None:
    try:
        DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
        for uploaded_file in uploaded_files:
            _save_uploaded_file(uploaded_file)
    except (OSError, ValueError) as error:
        status.update(label="Document upload failed", state="error")
        st.error(redact_sensitive_text(str(error)))
        return

    document_paths = _list_document_paths()
    if not document_paths:
        status.update(label="No documents to process", state="error")
        st.error("No PDF or TXT documents are available to process.")
        return

    loaded_documents: list[Document] = []
    loading_errors = []
    for path in document_paths:
        try:
            loaded_documents.extend(load_document(path))
        except DocumentLoadError as error:
            loading_errors.append(f"{path.name}: {error}")

    if loading_errors:
        st.warning("Some files could not be loaded:\n\n" + "\n".join(loading_errors))
    if not loaded_documents:
        status.update(label="Document loading failed", state="error")
        st.error("No readable PDF or TXT documents were found.")
        return

    try:
        chunks = chunk_documents(
            loaded_documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        embedding_model = create_embedding_model()
        vector_store = FaissVectorStore.from_documents(chunks, embedding_model)
        vector_store.save_local(VECTORSTORE_DIR)
    except (ImportError, MemoryError, OSError, RuntimeError, ValueError) as error:
        status.update(label="Document processing failed", state="error")
        st.error(redact_sensitive_text(str(error)))
        return

    st.session_state.retriever = HybridRetriever(vector_store)
    st.session_state.messages = []
    st.session_state.reranker = None
    st.session_state.reranker_config = None
    status.update(label="Document processing complete", state="complete")
    st.success(
        f"Processed {len(loaded_documents)} document page(s) into "
        f"{len(chunks)} chunks."
    )


def _load_saved_retriever() -> HybridRetriever:
    embedding_model = create_embedding_model()
    vector_store = FaissVectorStore.load_local(
        VECTORSTORE_DIR,
        embedding_model,
    )
    retriever = HybridRetriever(vector_store)
    st.session_state.retriever = retriever
    return retriever


def _get_reranker(enabled: bool, model_name: str) -> BGEReranker:
    config = (enabled, model_name)
    if st.session_state.get("reranker_config") != config:
        st.session_state.reranker = BGEReranker(
            enabled=enabled,
            model_name=model_name,
        )
        st.session_state.reranker_config = config
    return st.session_state.reranker


def _display_conversation() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                st.caption("Sources: " + ", ".join(message["sources"]))
            if message.get("warning"):
                st.warning(message["warning"])


st.set_page_config(page_title="Advanced RAG System", layout="wide")
st.title("Advanced RAG System")
st.write(
    "Upload PDF or TXT documents, then ask questions answered from their contents."
)

if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "reranker" not in st.session_state:
    st.session_state.reranker = None
if "reranker_config" not in st.session_state:
    st.session_state.reranker_config = None

with st.sidebar:
    st.header("Configuration")
    top_k = st.slider("Results to retrieve (top_k)", 1, 10, DEFAULT_TOP_K)
    chunk_size = st.slider("Chunk size", 100, 2000, 1000, step=100)
    chunk_overlap = st.slider("Chunk overlap", 0, 500, 200, step=25)
    reranking_enabled = st.checkbox("Enable BGE reranking", value=False)
    reranker_model = st.text_input(
        "BGE reranker model",
        value=DEFAULT_RERANKER_MODEL,
        disabled=not reranking_enabled,
    )
    if chunk_overlap >= chunk_size:
        st.error("Chunk overlap must be smaller than chunk size.")

st.subheader("Upload and process documents")
uploaded_files = st.file_uploader(
    "Choose PDF or TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True,
)
if uploaded_files:
    st.write("Selected files: " + ", ".join(file.name for file in uploaded_files))

if st.button(
    "Process documents",
    disabled=chunk_overlap >= chunk_size,
):
    if not uploaded_files:
        st.warning("Select at least one PDF or TXT file to process.")
    else:
        with st.status("Processing documents...", expanded=True) as process_status:
            _process_documents(
                uploaded_files,
                chunk_size,
                chunk_overlap,
                process_status,
            )

stored_paths = _list_document_paths()
if stored_paths:
    st.subheader("Stored documents")
    st.write(", ".join(path.name for path in stored_paths))
elif not uploaded_files:
    st.info("No documents uploaded yet.")

index_is_available = (
    st.session_state.retriever is not None
    or (
        (VECTORSTORE_DIR / "index.faiss").is_file()
        and (VECTORSTORE_DIR / "documents.json").is_file()
    )
)
if index_is_available and st.session_state.retriever is None:
    st.caption("A saved index is available and will load when you ask a question.")

st.subheader("Ask a question")
with st.form("question_form", clear_on_submit=True):
    question = st.text_input(
        "Question about your documents",
        disabled=not index_is_available,
    )
    ask_clicked = st.form_submit_button("Ask", disabled=not index_is_available)

if ask_clicked:
    if not question.strip():
        st.warning("Enter a question before clicking Ask.")
    else:
        try:
            retriever = st.session_state.retriever or _load_saved_retriever()
            reranker = _get_reranker(reranking_enabled, reranker_model)
            chat_model = create_gemini_chat_model()
            pipeline = RAGPipeline(
                retriever,
                chat_model,
                reranker=reranker,
                top_k=top_k,
            )
            with st.spinner("Searching documents and generating an answer..."):
                response = pipeline.ask(question)
        except (
            APIError,
            ImportError,
            MemoryError,
            OSError,
            RuntimeError,
            ValueError,
        ) as error:
            st.error(redact_sensitive_text(str(error)))
        else:
            st.session_state.messages.extend(
                [
                    {"role": "user", "content": question},
                    {
                        "role": "assistant",
                        "content": response.answer,
                        "sources": response.sources,
                        "warning": response.warning,
                    },
                ]
            )
            try:
                log_interaction(response)
            except OSError as error:
                st.warning(
                    "The answer was generated, but local logging failed: "
                    + redact_sensitive_text(str(error))
                )

if st.button("Clear conversation"):
    st.session_state.messages = []

_display_conversation()
