# FinTrace AI — datasets and real report sources

## Real reports for the MVP demonstration

For the first real-data demo, use two quarterly reports from the same company and accounting presentation. Infosys publishes both reports on its official investor-relations site:

- Q1 FY2027, quarter ended June 30, 2026: https://www.infosys.com/investors/reports-filings/quarterly-results/2026-2027/q1/documents/ifrs-inr-press-release.pdf
- Q2 FY2027, quarter ended September 30, 2026: https://www.infosys.com/investors/reports-filings/quarterly-results/2026-2027/q2/documents/ifrs-inr-press-release.pdf

Both documents are 8-page IFRS-INR press releases. They include management commentary, revenue growth, operating margin, EPS, free cash flow, AI revenue share, guidance, and other business context. The Q1 report was published July 23, 2026; the Q2 report was published October 23, 2026.

The same releases are embedded in the official NSE filings. The Q1 INR release occupies PDF pages 28–35 and the Q2 release occupies PDF pages 25–32. FinTrace was tested with both the complete filings and their extracted INR release sections. Evidence refers to physical pages in the uploaded file. [Q1 exchange filing](https://archives.nseindia.com/corporate/Infosys_23072026161911_Outcome23072026V1_1.pdf#page=28) · [Q2 exchange filing](https://archives.nseindia.com/corporate/Infosys_23102026160704_BM_Outcome_Oct232026_1.pdf#page=25)

FinTrace validates the quarterly column and excludes cumulative figures. One verified comparison shows revenue rising from ₹48,211 crore to ₹49,244 crore, a change of 2.14%. Operating margin moved from 21.1% to 21.0%, a change of −0.10 percentage points. Both figures are on page 1 of each standalone release.

## Financial PhraseBank — sentiment classification

The CSE472 notebook reads `Sentences_50Agree.txt` from the original Financial PhraseBank v1.0 archive. It validates the archive checksum, reads the sentiment labels from the source, and removes duplicate or conflicting sentences before creating a shared 70/15/15 train, validation, and test split. The source contains 4,846 financial-news sentences with at least 50% annotator agreement. [Dataset card](https://huggingface.co/datasets/takala/financial_phrasebank) · [Source archive](https://huggingface.co/datasets/takala/financial_phrasebank/blob/main/data/FinancialPhraseBank-v1.0.zip)

Financial PhraseBank is distributed under CC BY-NC-SA 3.0. Review its attribution, share-alike, and non-commercial conditions before redistribution or commercial use. [License](https://creativecommons.org/licenses/by-nc-sa/3.0/)

## FinQA — numerical reasoning extension

Project page: https://finqasite.github.io/
Official code: https://github.com/czyssrs/FinQA

FinQA contains roughly 2.8K financial reports and around 8K expert-annotated question-answer examples involving numerical reasoning over text and tables, with supporting evidence and reasoning programs. It is suitable for a later evaluation extension, not required for the first app demo. Review the repository and dataset terms before using or redistributing its files.

## Existing GitHub implementations worth studying

These are references, not dependencies of the supplied starter project:

- https://github.com/anishh3/financial-rag — multiple Infosys financial reports, Streamlit, BM25 + semantic retrieval, reranking and page-linked evidence. Its README notes that source PDFs and local indices are not bundled, and that report normalization expects Docling JSON before indexing.
- https://github.com/KeertyVakada/financial-report-intelligence-rag — hybrid retrieval and financial-aware evidence ranking over a report. Use as an architecture reference and inspect its current files and license before copying.
- https://github.com/gosainisharg/FinRAG — Streamlit, Sentence Transformers, ChromaDB and Ollama-based report retrieval. It requires local model/database setup.

Do not copy code into your project without checking the repository's `LICENSE`, preserving notices, and recording what you adapted. The supplied FinTrace MVP code is a separate starter implementation.
