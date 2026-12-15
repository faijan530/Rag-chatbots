"""Tests for configuring the Gemini chat model."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.gemini import DEFAULT_GEMINI_MODEL, create_gemini_chat_model


class GeminiFactoryTests(unittest.TestCase):
    @patch("src.gemini.ChatGoogleGenerativeAI")
    def test_reads_api_key_and_model_from_env_file(self, gemini_class) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            env_file = Path(temporary_directory) / ".env"
            env_file.write_text(
                "GOOGLE_API_KEY=test-key\nGEMINI_MODEL=gemini-test-model\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                model = create_gemini_chat_model(env_file=env_file)

        gemini_class.assert_called_once_with(
            model="gemini-test-model",
            api_key="test-key",
            temperature=0,
        )
        self.assertIs(model, gemini_class.return_value)

    @patch("src.gemini.ChatGoogleGenerativeAI")
    def test_uses_default_model_and_explicit_api_key(self, gemini_class) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            env_file = Path(temporary_directory) / "missing.env"
            with patch.dict(os.environ, {}, clear=True):
                create_gemini_chat_model(
                    api_key="test-key",
                    env_file=env_file,
                )

        gemini_class.assert_called_once_with(
            model=DEFAULT_GEMINI_MODEL,
            api_key="test-key",
            temperature=0,
        )

    def test_requires_an_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            env_file = Path(temporary_directory) / "missing.env"
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(ValueError, "GOOGLE_API_KEY"):
                    create_gemini_chat_model(env_file=env_file)


if __name__ == "__main__":
    unittest.main()
