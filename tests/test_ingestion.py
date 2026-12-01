import unittest

import pymupdf

from fintrace.ingestion import load_document, make_chunks


class DocumentIngestionTests(unittest.TestCase):
    def test_searchable_pdf_preserves_physical_page_number(self):
        with pymupdf.open() as pdf:
            pdf.new_page()
            pdf.new_page().insert_text((60, 80), "Revenue was INR 10 crore.")
            data = pdf.tobytes()
        document = load_document(data, "test.pdf")
        self.assertEqual(document["source_page_count"], 2)
        self.assertEqual(document["page_count"], 1)
        self.assertEqual(document["pages"][0]["page"], 2)
        self.assertEqual(document["chunks"][0]["page"], 2)

    def test_binary_pdf_errors_are_readable(self):
        with pymupdf.open() as pdf:
            pdf.new_page()
            blank = pdf.tobytes()
            locked = pdf.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                owner_pw="owner-password",
                user_pw="user-password",
            )
        for content, expected in [
            (blank, "No searchable text"),
            (locked, "password-protected"),
            (b"", "not a readable PDF"),
            (b"not a PDF", "not a readable PDF"),
        ]:
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, expected):
                load_document(content, "test.pdf")

    def test_txt_preserves_form_feed_boundaries_and_page_limit(self):
        document = load_document(b"\fPage two.\fPage three.", "test.txt", max_pages=2)
        self.assertEqual(document["pages"], [{"page": 2, "text": "Page two."}])
        self.assertEqual(document["source_page_count"], 3)
        self.assertTrue(document["truncated"])

    def test_long_searchable_passage_splits_into_bounded_chunks(self):
        text = "Revenue and operating costs " * 100
        chunks = make_chunks(text, "test.pdf", 7, max_chars=80)
        self.assertTrue(all(len(chunk["text"]) <= 80 for chunk in chunks))
        self.assertEqual(" ".join(chunk["text"] for chunk in chunks), text.strip())
        self.assertTrue(all(chunk["page"] == 7 for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
