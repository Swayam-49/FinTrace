# FinTrace AI — build roadmap

## Phase 1 — Professor-ready MVP

Included in the starter project:

- Streamlit interface and multi-file upload
- PDF/TXT extraction with page references
- Sentence-level financial sentiment with FinBERT and lexical fallback
- Financial metric mention extraction with supporting context
- Cross-report sentiment/theme comparison
- TF-IDF evidence retrieval and optional dense embedding retrieval
- Synthetic demo reports, unit tests, and a professor demo script

## Phase 2 — CSE472 syllabus coverage

Add experiments in Colab, keeping the app stable:

| Syllabus area | Planned experiment |
|---|---|
| Unit I | Tokenization variants, stopword handling, stemming/lemmatization, BoW, n-grams, TF-IDF |
| Unit II | Word2Vec, GloVe, cosine similarity, analogy, PCA and t-SNE |
| Unit III | RNN, LSTM, GRU and BiLSTM comparison with macro-F1 |
| Unit IV | Encoder-decoder with attention for short financial text summarization; BLEU/ROUGE evaluation |
| Unit V | BPE/WordPiece tokenization, BERT/FinBERT, NER, fine-tuning and transfer learning |
| Unit VI | Controlled text generation, greedy/beam/top-k/top-p decoding, perplexity, groundedness and hallucination checks |

Record actual training logs and evaluation outputs. Do not present illustrative or expected metrics as experimental results.

## Phase 3 — FinTrace intelligence features

Prioritize these in order:

1. Table-aware financial metric extraction and unit normalization
2. Guidance and management-claim extraction, including expected period and source location
3. Claim tracking: management statement versus later reported result
4. Change detection across periods with evidence links
5. Relationship extraction between company, business segment, event, metric and risk
6. Optional LLM synthesis over retrieved evidence with explicit citations and an abstain-on-weak-evidence rule
7. Retrieval evaluation and answer-grounding evaluation

## Phase 4 — Deployment and portfolio polish

- Add file-size limits and persistent document metadata
- Add exportable analysis report
- Add tests for malformed PDFs, scanned PDFs, multiple periods and unit mismatches
- Deploy on Streamlit Community Cloud
- Record a two-minute demo video

## MVP exclusions

Do not build user accounts, multi-agent orchestration, stock-price prediction, real-time market feeds, payments, or a separate React/FastAPI stack before the professor demo. Those additions increase setup and debugging time without proving the core NLP pipeline.
