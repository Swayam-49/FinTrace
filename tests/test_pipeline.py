import unittest
from pathlib import Path
from unittest.mock import patch

from fintrace.analysis import analyze_document, compare_documents
from fintrace.ingestion import load_document
from fintrace.retrieval import retrieve_evidence


class FinTracePipelineTests(unittest.TestCase):
    def setUp(self):
        sample_dir = Path(__file__).resolve().parents[1] / "sample_data"
        self.documents = []
        for path in sorted(sample_dir.glob("*.txt")):
            document = load_document(path.read_bytes(), path.name)
            self.documents.append(analyze_document(document, use_finbert=False))

    def test_two_demo_documents_load(self):
        self.assertEqual(len(self.documents), 2)
        self.assertTrue(all(document["chunks"] for document in self.documents))

    def test_financial_metric_mentions_are_found(self):
        names = {row["Metric"] for document in self.documents for row in document["metrics"]}
        self.assertIn("Revenue", names)
        self.assertIn("Net Profit", names)

    def test_report_comparison(self):
        result = compare_documents(list(reversed(self.documents)))
        self.assertEqual(len(result["sentiment"]), 2)
        self.assertEqual([period["period"] for period in result["comparison_periods"]], ["Q1 FY2025", "Q2 FY2025"])
        metrics = {row["Metric"]: row for row in result["metric_comparison"]}
        self.assertEqual(metrics["Revenue"]["Status"], "Verified")
        self.assertEqual(metrics["Revenue"]["Change"], "+6.05%")
        self.assertEqual(metrics["Operating Margin"]["Change"], "-2.20 pp")
        self.assertEqual(metrics["Operating Margin"]["Later Page"], 1)
        self.assertIn("pressure on margins", metrics["Operating Margin"]["Later Commentary"])
        self.assertEqual(metrics["Operating Margin"]["Later Commentary Page"], 1)

    def test_comparison_abstains_for_unknown_company_period_or_units(self):
        original = "\n".join(page["text"] for page in self.documents[1]["pages"])
        for replacement, substituted in [
            ("NORTHSTAR TECHNOLOGIES", "OTHER TECHNOLOGIES"),
            ("Q2 FY2025", "Q1 FY2025"),
            ("INR 13,150 crore", "USD 13,150 million"),
            ("INR 13,150 crore", "INR 13,150 million"),
            ("FICTIONAL DEMONSTRATION REPORT", "UNAUDITED PREVIEW"),
        ]:
            with self.subTest(substituted=substituted):
                content = original.replace(replacement, substituted).encode("utf-8")
                report = analyze_document(load_document(content, "TEST.txt"), use_finbert=False)
                result = compare_documents([self.documents[0], report])
                revenue = next(row for row in result["metric_comparison"] if row["Metric"] == "Revenue")
                self.assertEqual(revenue["Change"], "Unavailable")
                self.assertEqual(revenue["Status"], "Not verified")

    def test_comparison_with_zero_or_negative_base_retains_verified_values(self):
        original = "\n".join(page["text"] for page in self.documents[0]["pages"])
        for value in ("0", "-10"):
            with self.subTest(value=value):
                content = original.replace("12,400", value).encode("utf-8")
                earlier = analyze_document(load_document(content, "TEST.txt"), use_finbert=False)
                result = compare_documents([earlier, self.documents[1]])
                revenue = next(row for row in result["metric_comparison"] if row["Metric"] == "Revenue")
                self.assertEqual(revenue["Status"], "Verified")
                self.assertIn("zero or negative", revenue["Change"])

    def test_inr_press_release_uses_current_quarter_column(self):
        # Fictional amounts exercise the official layout and period labels.
        highlights = (
            "IFRS – INR Press Release\nInfosys Limited – Press Release Page 1 of 8\n"
            "For the quarter ended September 30, 2026\n• Reported revenues at ₹200 crore\n"
            "For the six months ended September 30, 2026\n• Reported revenues at ₹450 crore"
        )
        statement = (
            "Infosys Limited and Subsidiaries\n"
            "Condensed Consolidated Statement of Comprehensive Income under IFRS for:\n"
            "(In ₹ crore except per equity share data)\nParticulars\n"
            "3 months ended September 30, 2026\n3 months ended September 30, 2025\n"
            "6 months ended September 30, 2026\n6 months ended September 30, 2025\n"
            "Operating profit\n40\n30\n80\n65\n"
        )
        content = (highlights + "\f" * 6 + statement).encode("utf-8")
        report = analyze_document(load_document(content, "synthetic_layout.txt"), use_finbert=False)
        metrics = {row["Metric"]: row for row in report["verified_metrics"]}
        self.assertEqual(metrics["Revenue"]["Extracted value (raw)"], "₹200 crore")
        self.assertEqual(metrics["Operating Profit"]["Extracted value (raw)"], "₹40 crore")
        self.assertEqual(metrics["Operating Profit"]["Page"], 7)

        conflicting_header = statement.replace("3 months ended September 30, 2026", "3 months ended June 30, 2026")
        content = (highlights + "\f" * 6 + conflicting_header).encode("utf-8")
        conflicting = analyze_document(load_document(content, "synthetic_layout.txt"), use_finbert=False)
        self.assertEqual(conflicting["verified_metrics"], [])

    def test_financial_metric_values_do_not_cross_sentence_boundaries(self):
        from fintrace.analysis import extract_metric_mentions
        q1 = {
            "document": "Q1.pdf",
            "page": 1,
            "text": "Delivered $5,082 million in Q1 revenues. Operating margin was 21.1%. AI revenues were 8.2%. Free cash flow was $0.96 billion."
        }
        q2 = {
            "document": "Q2.pdf",
            "page": 1,
            "text": "Delivered $5,145 million in Q2 revenues. Operating margin was 21.0%. AI revenue was 10.5%. Free cash flow was $0.93 billion."
        }
        first = extract_metric_mentions([q1])
        second = extract_metric_mentions([q2])
        first_values = {row["Metric"]: row["Extracted value (raw)"] for row in first}
        second_values = {row["Metric"]: row["Extracted value (raw)"] for row in second}
        self.assertEqual(first_values["Revenue"], "$5,082 million")
        self.assertEqual(second_values["Revenue"], "$5,145 million")
        self.assertEqual(first_values["Ai Revenue Share"], "8.2%")
        self.assertEqual(second_values["Ai Revenue Share"], "10.5%")

    def test_tfidf_retrieval_returns_sources(self):
        result = retrieve_evidence("What happened to operating costs?", self.documents, use_embeddings=False)
        self.assertTrue(result)
        self.assertIn("document", result[0])
        self.assertIn("page", result[0])

    @patch("fintrace.analysis._load_finbert", side_effect=ImportError("FinBERT dependencies unavailable"))
    def test_finbert_unavailable_identifies_lexicon_fallback(self, load_finbert):
        content = b"Revenue increased as the company reported strong growth and improved profit."
        document = analyze_document(load_document(content, "report.txt"), use_finbert=True)

        load_finbert.assert_called_once_with()
        self.assertEqual(document["sentiment_method"], "Lexicon baseline (FinBERT unavailable)")
        self.assertEqual(document["sentiment_counts"], {"positive": 1, "neutral": 0, "negative": 0})
        self.assertEqual(document["sentiment_rows"][0]["page"], 1)


if __name__ == "__main__":
    unittest.main()
