"""Basic Streamlit interface smoke tests."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class StreamlitAppTests(unittest.TestCase):
    def test_initial_page_renders(self) -> None:
        app = AppTest.from_file(APP_PATH, default_timeout=10).run()

        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Advanced RAG System")
        self.assertEqual(len(app.file_uploader), 1)
        self.assertTrue(any(button.label == "Process documents" for button in app.button))
        self.assertTrue(any(button.label == "Clear conversation" for button in app.button))
        self.assertTrue(
            any(
                field.label == "Question about your documents"
                for field in app.text_input
            )
        )

    def test_process_button_requires_a_selected_file(self) -> None:
        app = AppTest.from_file(APP_PATH, default_timeout=10).run()
        next(
            button
            for button in app.button
            if button.label == "Process documents"
        ).click()
        app.run()

        self.assertTrue(
            any(
                "Select at least one PDF or TXT file" in warning.value
                for warning in app.warning
            )
        )


if __name__ == "__main__":
    unittest.main()
