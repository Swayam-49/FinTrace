# FinTrace AI progress

## 1 December 2026

### Application

- Rebuilt the Streamlit workspace with a light palette, compact navigation rail, colored icons, and one report intake panel. Overview groups metric mentions, sentiment, and page-linked passages. Documents, Compare, Ask FinTrace, and Evaluation retain their own views and exports.
- The existing Python 3.12.4 environment runs Streamlit 1.67.0. This working folder has no Git metadata. The baseline suite passed all five tests before changes.
- Checked the empty and sample-loaded views in the local browser. The desktop workspace fit the preview width and the comparison CSV downloaded successfully.

### Local verification

- Official Infosys Q1 and Q2 FY2027 releases parsed end to end, including the standalone INR sections and the complete public exchange filings. Eight quarter-to-quarter metric pairs verified. Revenue rose from ₹48,211 crore to ₹49,244 crore (+2.14%) and operating margin moved from 21.1% to 21.0% (−0.10 percentage points). Management commentary on margins is linked to Q2 release page 1.
- The verified upload flow used FinBERT on 79 Q1 and 102 Q2 sentences. CPU inference and MiniLM search ran in the project environment with PyTorch 2.11.0+cpu. TF-IDF and MiniLM return source passages, reuse workspace indexes, and can abstain when scores are weak. `pip check` passed.
- The RTX 4050 (6,141 MiB) was detected. The official CUDA wheel download timed out, so CUDA inference remains unverified. The partial download was removed and CPU inference remains available.
- `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` passed 18 tests covering upload, navigation, exports, PDF/TXT ingestion, comparison, fallback, and retrieval.

### CSE472

- The executed notebook trained TF-IDF plus logistic regression, a packed BiLSTM, and both Word2Vec variants. On the same 725 held-out Financial PhraseBank sentences, TF-IDF plus logistic regression achieved 77.10% accuracy and 73.15% macro-F1. BiLSTM achieved 60.14% accuracy and 53.98% macro-F1.
- The completed Tesla T4 run compared all three classifiers on the same 725 held-out sentences. Accuracy and macro-F1 were 77.10% and 73.15% for TF-IDF plus logistic regression, 59.03% and 53.30% for BiLSTM, and 84.55% and 83.37% for fine-tuned DistilBERT. The higher BiLSTM score in the earlier entry belongs to the separate CPU run.
- Imported the three Colab metrics rows and seven plots from the attached executed notebook into `results/colab_t4/`. Evaluation displays this run. The prior CPU artifacts, including its split IDs and predictions, remain under `results/`. FinBERT and MiniLM results are demonstrations.
- Recomputed all four metrics for each classifier from its confusion matrix, checked both DistilBERT plots through Streamlit AppTest, and confirmed the Colab results view in the browser. All 18 regression tests passed after the import.
- Next milestone is the professor demo using the official reports and the completed Evaluation page. Colab saved the per-example predictions and DistilBERT checkpoint under `My Drive/FinTrace/runs/20261201T135533813776Z`. Import the checkpoint separately if DistilBERT inference is needed in the app.

