import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


def click(app, label):
    return next(button for button in app.button if button.label == label).click().run()


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        self.app = AppTest.from_file(str(app_path), default_timeout=15).run()
        self.assertFalse(self.app.exception)
        self.app.checkbox(key="finbert_enabled").uncheck().run()

    def navigate(self, page):
        click(self.app, page)
        self.assertFalse(self.app.exception)

    def test_sample_navigation_search_export_and_clear(self):
        self.assertEqual(self.app.header[0].value, "Analyze reports")
        click(self.app, "Load sample reports")
        self.assertFalse(self.app.exception)
        self.assertTrue(self.app.session_state["demo_mode"])
        self.assertEqual(len(self.app.session_state["documents"]), 2)
        self.assertEqual(self.app.header[0].value, "Overview")

        self.navigate("Documents")
        self.assertIn("NORTHSTAR TECHNOLOGIES", self.app.text_area[0].value)
        self.navigate("Compare")
        self.assertTrue(any(
            button.proto.label == "Export comparison CSV" for button in self.app.get("download_button")
        ))

        self.navigate("Ask FinTrace")
        self.app.text_input[0].set_value("What does management say about operating costs?")
        click(self.app, "Find evidence")
        result = self.app.session_state["search_result"]
        self.assertTrue(result["items"])
        self.assertEqual(result["method"], "TF-IDF")
        self.navigate("Evaluation")
        self.navigate("Ask FinTrace")
        self.assertEqual(self.app.session_state["search_result"], result)

        self.app.text_input[0].set_value("qzxvplm unrelatedxyz")
        click(self.app, "Find evidence")
        self.assertEqual(self.app.session_state["search_result"]["items"], [])
        self.navigate("Documents")
        click(self.app, "Clear workspace")
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.session_state["documents"])
        self.assertEqual(self.app.header[0].value, "Analyze reports")

    @unittest.skipUnless(hasattr(AppTest, "file_uploader"), "AppTest upload requires recent Streamlit")
    def test_upload_keeps_distinct_report_names_and_reports_empty_file(self):
        self.app.file_uploader[0].set_value([
            ("quarter.txt", b"The company reported revenue of INR 42 crore.", "text/plain"),
            ("quarter.txt", b"The company reported revenue of INR 43 crore.", "text/plain"),
            ("quarter (2).txt", b"The company reported revenue of INR 44 crore.", "text/plain"),
            ("empty.txt", b"", "text/plain"),
        ]).run()
        click(self.app, "Analyze reports")
        self.assertFalse(self.app.exception)
        names = [document["name"] for document in self.app.session_state["documents"]]
        self.assertEqual(names, ["quarter.txt", "quarter (3).txt", "quarter (2).txt"])
        self.assertIn("No searchable text", self.app.error[0].value)
        self.assertFalse(self.app.session_state["demo_mode"])
