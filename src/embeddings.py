"""Create a CPU-friendly Hugging Face embedding model."""

from langchain_huggingface import HuggingFaceEmbeddings

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def create_embedding_model(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> HuggingFaceEmbeddings:
    """Create normalized sentence embeddings using the CPU by default."""
    if not model_name.strip():
        raise ValueError("model_name cannot be empty.")

    return HuggingFaceEmbeddings(
        model=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
