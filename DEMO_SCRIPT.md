# FinTrace AI | CSE472 demo

## Two-minute walkthrough

1. Upload the official Infosys Q1 and Q2 FY2027 IFRS-INR releases and select **Analyze reports**. Explain that text extraction retains physical page numbers. **Load sample reports** opens the fictional Northstar fallback. [Official report sources](DATASETS_AND_SAMPLE_REPORTS.md)
2. Open **Compare**. Select **Operating Margin** under **Inspect comparison evidence**. The quarter ended June 30, 2026 reports 21.1% and the quarter ended September 30, 2026 reports 21.0%, a change of −0.10 percentage points. Show the two sources and the Q2 CFO commentary. Revenue increased 2.14% between these quarters. [Q1 release](https://www.infosys.com/investors/reports-filings/quarterly-results/2026-2027/q1/documents/ifrs-inr-press-release.pdf) · [Q2 release](https://www.infosys.com/investors/reports-filings/quarterly-results/2026-2027/q2/documents/ifrs-inr-press-release.pdf)
3. In **Ask FinTrace**, search for “What did management say about costs, operational efficiency and stable margins?” Show the source passage and its page. Switch to MiniLM in **Search settings** to show how dense retrieval can change the ranking.
4. Open **Overview** and point out the displayed sentiment method. Open **Evaluation** and show DistilBERT's **83.37% macro-F1** against TF-IDF plus logistic regression's **73.15%** and the BiLSTM's **53.30%** on the same 725 test sentences. Open the DistilBERT confusion matrix or a Word2Vec PCA under **Experiment plots**. [Colab results](results/colab_t4/classification_results.csv)

## Viva notes

- **Comparison.** The app establishes the company, quarter, basis, metric definition, currency and scale before calculating a change. Related management excerpts are attributed to the source. For unrecognized layouts, the app displays metric candidates and abstains from numeric change calculations.
- **Sentiment.** FinBERT classifies the first 120 eligible sentences per report. The displayed scores concern sampled language. The app explicitly identifies the lexicon fallback when it runs.
- **Retrieval.** TF-IDF ranks lexical overlap and MiniLM ranks embedding similarity. Each hit retains its report and page. Weak or absent matches can leave the result empty.
- **Evaluation.** TF-IDF plus logistic regression, BiLSTM, and DistilBERT use the same held-out Financial PhraseBank split. The DistilBERT checkpoint was selected by validation macro-F1 before scoring the test set. Macro-F1 weights each class equally. FinBERT is demonstrated separately because its training overlaps the benchmark dataset. [Executed T4 notebook](notebooks/FinTrace_CSE472_Experiments_Colab.ipynb)

