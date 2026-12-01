# FinTrace AI

**Intelligent Financial & Business Document Analysis** · CSE472 — Deep Learning for Natural Language Processing

FinTrace AI is an NLP-powered financial document analysis workspace that extracts key business metrics, analyzes financial-language sentiment, validates cross-period changes, and retrieves source-backed evidence linked to original page numbers.

---

## Key Features

- **Page-Aware Ingestion (`fintrace/ingestion.py`):** Extracts text from searchable PDF (via PyMuPDF) and TXT reports while preserving physical page references and chunk boundaries.
- **Financial Sentiment Analysis (`fintrace/analysis.py`):** Classifies up to the first 120 eligible sentences per report using **FinBERT** (`ProsusAI/finbert`), with an explicit **lexicon fallback** when Transformer models are unavailable.
- **Period- & Unit-Validated Comparison (`fintrace/comparison.py`):** Matches comparable financial metrics across reporting periods only when company, reporting basis, metric definition, currency, and unit scale align in chronological order (reporting percentage changes and percentage-point margin shifts, and abstaining on mismatched/unverified layouts).
- **Evidence-Grounded Search (`fintrace/retrieval.py`):** Supports sparse **TF-IDF** (default) and dense **MiniLM** (`sentence-transformers/all-MiniLM-L6-v2`) semantic retrieval, returning passages with report name, page number, and similarity scores—and abstaining on weak matches.
- **Interactive Workspace (`app.py`):** Clean Streamlit UI with five views—**Overview**, **Documents**, **Compare**, **Ask FinTrace**, and **Evaluation**—plus sample demo data and CSV exports.

---

## Pipeline Architecture

```text
PDF / TXT Reports
  └─▶ Page-aware ingestion & chunking (PyMuPDF / TXT)
        ├─▶ Financial sentiment (FinBERT / Lexicon fallback)
        ├─▶ Metric mention extraction & source context
        ├─▶ Period- & unit-validated cross-report comparison
        └─▶ Evidence retrieval (TF-IDF / MiniLM) with page citations
```

---

## Project Structure

```text
FinTrace/
├── app.py                              # Streamlit application
├── .streamlit/config.toml              # UI theme & server configuration
├── fintrace/
│   ├── ingestion.py                    # PDF/TXT reading & page-aware chunking
│   ├── analysis.py                     # FinBERT/lexicon sentiment & metric extraction
│   ├── comparison.py                   # Period/unit validation & delta computation
│   └── retrieval.py                    # TF-IDF & MiniLM evidence retrieval
├── notebooks/
│   └── FinTrace_CSE472_Experiments_Colab.ipynb  # Executed Colab T4 experiments
├── results/
│   ├── colab_t4/                       # T4 classification CSV, plots & provenance
│   └── ...                             # Baseline CPU artifacts & split IDs
├── sample_data/                        # Fictional Northstar sample reports
├── tests/                              # Unit & Streamlit AppTest suite (18 tests)
├── requirements.txt                    # Core runtime dependencies
├── requirements-models.txt             # Optional PyTorch / Transformers / MiniLM
├── DATASETS_AND_SAMPLE_REPORTS.md      # Official report sources & dataset notes
└── DEMO_SCRIPT.md                      # Walkthrough & viva talking points
```

---

## Setup & Run Locally

> **Note:** Use Python 3.12 (Windows `py -3.12`).

### 1. Create environment & install dependencies

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(Optional)* Install PyTorch, Transformers, and Sentence Transformers to enable **FinBERT** and **MiniLM** inference (first run downloads public model weights; CPU inference works out of the box):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-models.txt
```

### 2. Launch the app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### 3. Using the workspace

1. Upload searchable PDF or TXT financial reports, or click **Load sample reports** to explore the fictional Northstar Technologies dataset.
2. Review extracted metrics, sampled sentiment, and key passages in **Overview**, or inspect raw page text in **Documents**.
3. Use **Compare** to inspect verified period-over-period metric changes and linked management commentary.
4. Query reports in **Ask FinTrace** (TF-IDF default, or enable MiniLM in **Search settings**).
5. Open **Evaluation** to inspect CSE472 benchmark metrics, plots, and CSV exports.

For official real-world test reports (Infosys Q1 & Q2 FY2027 IFRS-INR releases), see [DATASETS_AND_SAMPLE_REPORTS.md](DATASETS_AND_SAMPLE_REPORTS.md) and [DEMO_SCRIPT.md](DEMO_SCRIPT.md).

---

## CSE472 Experiments & Evaluation

Controlled 3-class sentiment classification (`negative`, `neutral`, `positive`) evaluated on **725 held-out sentences** from **Financial PhraseBank v1.0 (`sentences_50agree`)** after deduplication and a stratified 70/15/15 split (`seed = 42`) on a Google Colab Tesla T4 GPU:

| Model | Accuracy | Macro-F1 | Notes |
|---|---:|---:|---|
| **TF-IDF + Logistic Regression** | 77.10% | 73.15% | Unigram/bigram TF-IDF, class-weighted |
| **Packed BiLSTM** | 59.03% | 53.30% | Training-only vocab, packed sequences |
| **Fine-tuned DistilBERT** | **84.55%** | **83.37%** | `distilbert/distilbert-base-uncased`, selected by val macro-F1 |

- The Colab notebook also trained **Word2Vec (CBOW & Skip-Gram)** embeddings (PCA visualizations in `results/colab_t4/`).
- **FinBERT (`ProsusAI/finbert`)** is demonstrated separately for domain inference rather than scored on PhraseBank, since its original pretraining/fine-tuning overlaps Financial PhraseBank.
- Artifacts: [Executed T4 notebook](notebooks/FinTrace_CSE472_Experiments_Colab.ipynb) · [Colab results CSV](results/colab_t4/classification_results.csv) · [Colab provenance](results/colab_t4/provenance.json)

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Covers PDF/TXT ingestion, page-number preservation, FinBERT lexicon fallback, period/unit comparison abstention, TF-IDF & MiniLM retrieval, and Streamlit workspace navigation/exports (18 tests).

---

## Known Limitations

- Text extraction requires searchable PDFs; image-only/scanned PDFs require OCR (not included).
- Automated metric comparison is validated for tested Infosys INR quarterly layouts and the synthetic sample format; unrecognized table layouts display candidate values without asserting numeric deltas.
- Sentiment classification evaluates up to the first 120 eligible sentences per report and reflects sampled language signals, not audited financial health.

---

## Licenses & Attribution

- **Financial PhraseBank:** CC BY-NC-SA 3.0 ([dataset card](https://huggingface.co/datasets/takala/financial_phrasebank))
- **FinBERT (`ProsusAI/finbert`):** CC BY-NC-SA 4.0 ([model card](https://huggingface.co/ProsusAI/finbert))
- **MiniLM (`sentence-transformers/all-MiniLM-L6-v2`):** Apache 2.0 ([model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2))
