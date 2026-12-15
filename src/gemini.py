"""Configure the Gemini chat model from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def create_gemini_chat_model(
    api_key: str | None = None,
    model_name: str | None = None,
    env_file: str | Path | None = None,
) -> ChatGoogleGenerativeAI:
    """Create a deterministic Gemini chat model using a local or env API key."""
    dotenv_path = (
        Path(env_file)
        if env_file is not None
        else Path(__file__).resolve().parents[1] / ".env"
    )
    load_dotenv(dotenv_path=dotenv_path)

    resolved_api_key = api_key or os.getenv("GOOGLE_API_KEY")
    if resolved_api_key is None or not resolved_api_key.strip():
        raise ValueError(
            "GOOGLE_API_KEY is missing. Add it to the project .env file or environment."
        )

    resolved_model_name = (
        model_name or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    )
    if not resolved_model_name.strip():
        raise ValueError("GEMINI_MODEL cannot be empty.")

    return ChatGoogleGenerativeAI(
        model=resolved_model_name.strip(),
        api_key=resolved_api_key.strip(),
        temperature=0,
    )
