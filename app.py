from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path

import pandas as pd
import streamlit as st

from fintrace.analysis import analyze_document, build_business_summary, compare_documents
from fintrace.ingestion import load_document
from fintrace.retrieval import EvidenceIndex, MIN_DENSE_SIMILARITY

ROOT = Path(__file__).resolve().parent
NAVIGATION = {
    "Overview": ("overview", "space_dashboard"),
    "Documents": ("documents", "description"),
    "Compare": ("compare", "compare_arrows"),
    "Ask FinTrace": ("ask", "search"),
    "Evaluation": ("evaluation", "monitoring"),
}
SENTIMENT_LABELS = ("positive", "neutral", "negative")

st.set_page_config(page_title="FinTrace AI", layout="wide", initial_sidebar_state="auto")
st.markdown(
    """
    <style>
    .block-container { max-width: 72rem; padding: 4.65rem clamp(1.1rem, 4vw, 3.5rem) 3rem; }
    .block-container h2 { font-size: 1.95rem; letter-spacing: -.035em; }
    .block-container h3 { font-size: 1.3rem; letter-spacing: -.02em; }
    [data-testid="stSidebar"] { border-right: 1px solid #e4e6f2; }
    .ft-brand { display: flex; gap: .65rem; align-items: center; padding: .15rem .4rem 1rem; }
    .ft-brand strong { display: block; font-size: 1.15rem; letter-spacing: -.035em; }
    .ft-brand small { display: block; font-size: .75rem; color: #555d77; }
    .ft-mark { display: flex; align-items: end; justify-content: center; gap: 3px; width: 2rem;
      height: 2rem; padding: .5rem; border-radius: .5rem; background: #5148aa; }
    .ft-mark i { width: 3px; border-radius: 2px; background: #fff; }
    .ft-mark i:nth-child(1) { height: 40%; }
    .ft-mark i:nth-child(2) { height: 70%; }
    .ft-mark i:nth-child(3) { height: 100%; }
    .st-key-fintrace_nav[data-testid="stVerticalBlock"] { gap: .25rem; }
    .st-key-fintrace_nav button { width: 100%; justify-content: flex-start; min-height: 2.35rem;
      border: 1px solid transparent; border-radius: .45rem; background: transparent; color: #283149; }
    .st-key-fintrace_nav button > div { justify-content: flex-start; }
    .st-key-fintrace_nav button:hover { background: #ebeaf7; color: #30315d; }
    .st-key-fintrace_nav button[kind="primary"] { background: #e5e1f9; color: #382879; font-weight: 600; }
    .st-key-fintrace_nav [data-testid="stIconMaterial"] { color: var(--nav-icon, #5148aa); }
    .st-key-nav_documents { --nav-icon: #246c60; }
    .st-key-nav_compare { --nav-icon: #986222; }
    .st-key-nav_ask { --nav-icon: #246b99; }
    .st-key-nav_evaluation { --nav-icon: #873f71; }
    .st-key-sample_reports button { background: #eeebff; border-color: #e5defa; color: #44338b; }
    .st-key-sample_reports button:hover { background: #e6dffb; border-color: #cfc3f0; color: #382879; }
    </style>
    """,
    unsafe_allow_html=True,
)

state = st.session_state
for key, default in {
    "documents": [],
    "demo_mode": False,
    "analysis_errors": [],
    "analysis_signature": None,
    "evidence_index": None,
    "search_result": None,
    "upload_version": 0,
    "navigation": "Overview",
}.items():
    state.setdefault(key, default)


def csv_download(frame, label, filename):
    if not frame.empty:
        st.download_button(
            label, frame.to_csv(index=False).encode("utf-8-sig"), file_name=filename, mime="text/csv"
        )


def show_table(frame):
    st.dataframe(frame, hide_index=True)


def source_passage(document, page, text, *, key, detail=None):
    label = f"{document} · Page {page}"
    if detail:
        label += f" · {detail}"
    text_id = sha256(text.encode()).hexdigest()[:12]
    with st.expander(label):
        st.text_area("Source excerpt", text, key=f"{key}_{text_id}", disabled=True,
                     height=140, label_visibility="collapsed")


def unique_inputs(inputs):
    remaining = Counter(filename for filename, _ in inputs)
    used = set()
    for filename, content in inputs:
        remaining[filename] -= 1
        path = Path(filename)
        name = filename
        suffix = 2
        while name in used or (name != filename and remaining[name]):
            name = f"{path.stem} ({suffix}){path.suffix}"
            suffix += 1
        used.add(name)
        yield name, content


def analyze_inputs(inputs, *, demo, use_finbert, max_pages):
    signature = (
        demo,
        use_finbert,
        max_pages,
        tuple((name, sha256(content).digest()) for name, content in inputs),
    )
    if signature == state.analysis_signature:
        st.info("These reports are already analyzed with the selected settings.")
        return

    documents, errors = [], []
    progress = st.progress(0, text="Reading reports…")
    for index, (name, content) in enumerate(unique_inputs(inputs)):
        progress.progress(index / len(inputs), text=f"Analyzing {name}")
        try:
            document = load_document(content, name, max_pages=max_pages)
            documents.append(analyze_document(document, use_finbert=use_finbert))
        except Exception as exc:
            errors.append(f"{name} · {exc}")
    progress.empty()
    state.analysis_errors = errors
    if documents:
        state.documents = documents
        state.demo_mode = demo
        state.evidence_index = None
        state.search_result = None
        model_failed = any("FinBERT unavailable" in doc["sentiment_method"] for doc in documents)
        state.analysis_signature = signature if not errors and not model_failed else None
        state.upload_version += 1
    st.rerun()


def clear_workspace():
    state.documents = []
    state.demo_mode = False
    state.analysis_errors = []
    state.analysis_signature = None
    state.evidence_index = None
    state.search_result = None
    state.upload_version += 1
    state.navigation = "Overview"


def set_page(page):
    state.navigation = page


with st.sidebar:
    st.markdown(
        '<div class="ft-brand"><span class="ft-mark" aria-hidden="true"><i></i><i></i><i></i></span>'
        '<div><strong>FinTrace</strong><small>Financial report intelligence</small></div></div>',
        unsafe_allow_html=True,
    )
    with st.container(key="fintrace_nav"):
        for name, (route, icon) in NAVIGATION.items():
            st.button(
                name, key=f"nav_{route}", icon=f":material/{icon}:",
                type="primary" if state.navigation == name else "secondary",
                width="stretch", on_click=set_page, args=(name,),
            )


def report_controls():
    files = st.file_uploader(
        "Reports",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Searchable PDFs or plain text, up to 50 MB per file.",
        key=f"upload_{state.upload_version}",
    )
    with st.expander("Analysis settings"):
        use_finbert = st.checkbox(
            "Use FinBERT for sentiment",
            value=state.get("preferred_finbert", True),
            key="finbert_enabled",
            help="FinBERT uses a local Transformer. Its first run may download the model. "
            "If unavailable, the analysis shows the lexicon baseline method.",
        )
        max_pages = st.slider("Maximum pages per report", 10, 250, state.get("preferred_pages", 100), 10,
                              key="report_page_limit")
        state.preferred_finbert = use_finbert
        state.preferred_pages = max_pages
    with st.container(horizontal=True, gap="small"):
        run = st.button("Analyze reports", type="primary", icon=":material/analytics:", disabled=not files)
        demo = st.button(
            "Load sample reports", key="sample_reports", icon=":material/folder_open:",
            help="Analyze two fictional quarterly reports.",
        )
        if state.documents:
            st.button("Clear workspace", type="tertiary", on_click=clear_workspace)

    if run:
        analyze_inputs(
            [(file.name, file.getvalue()) for file in files],
            demo=False,
            use_finbert=use_finbert,
            max_pages=max_pages,
        )
    if demo:
        paths = sorted((ROOT / "sample_data").glob("demo_company_*.txt"))
        try:
            inputs = [(path.name, path.read_bytes()) for path in paths]
        except OSError as exc:
            st.error(f"Unable to read the sample reports. {exc}")
            return
        if inputs:
            analyze_inputs(inputs, demo=True, use_finbert=use_finbert, max_pages=max_pages)
        else:
            st.error("The sample reports are missing from sample_data.")


def show_sentiment(documents):
    st.subheader("Sentiment")
    st.caption("First 120 eligible sentences per report. Scores describe language in the sampled text.")
    show_table(pd.DataFrame([
        {
            "Report": doc["name"],
            **{label.title(): doc["sentiment_counts"].get(label, 0) for label in SENTIMENT_LABELS},
            "Method": doc["sentiment_method"],
        }
        for doc in documents
    ]))
    with st.expander("Inspect and export classified sentences"):
        names = [doc["name"] for doc in documents]
        choice = st.selectbox("Report", range(len(documents)), format_func=names.__getitem__, key="sentiment_report")
        rows = pd.DataFrame(documents[choice]["sentiment_rows"])
        if rows.empty:
            st.caption("No sentences were long enough to classify.")
            return
        selection = st.multiselect("Sentiment", SENTIMENT_LABELS, default=SENTIMENT_LABELS)
        filtered = rows[rows["sentiment"].isin(selection)].rename(columns={
            "document": "Report", "page": "Page", "sentence": "Sentence",
            "sentiment": "Sentiment", "confidence": "Score",
        })
        show_table(filtered)
        csv_download(filtered, "Export sentiment CSV", "sentiment.csv")


def show_metric_mentions(documents):
    rows = pd.DataFrame([row for doc in documents for row in doc["metrics"]])
    with st.expander("Metric mentions and source evidence"):
        if rows.empty:
            st.caption("No metric mentions were extracted.")
            return
        labels = st.multiselect("Metrics", sorted(rows["Metric"].unique()))
        reports = st.multiselect("Reports", list(rows["Document"].unique()))
        if labels:
            rows = rows[rows["Metric"].isin(labels)]
        if reports:
            rows = rows[rows["Document"].isin(reports)]
        show_table(rows.drop(columns=["Evidence context"], errors="ignore"))
        csv_download(rows, "Export metric mentions CSV", "financial_metric_mentions.csv")
        if not rows.empty:
            items = rows.to_dict("records")
            selected = st.selectbox(
                "Source mention",
                range(len(items)),
                format_func=lambda index: (
                    f"{items[index]['Metric']} · {items[index]['Extracted value (raw)']} "
                    f"· {items[index]['Document']} · Page {items[index]['Page']}"
                ),
            )
            item = items[selected]
            st.text_area("Source excerpt", item["Evidence context"], disabled=True, height=115)


def show_comparison_table(result, *, compact=False):
    rows = result["metric_comparison"]
    if not rows:
        st.caption("No matching metric mentions were found.")
        return

    periods = result["comparison_periods"]
    if len(periods) == 2 and all(period.get("period") for period in periods):
        st.caption(f"{periods[0]['period']} → {periods[1]['period']}")
    frame = pd.DataFrame(rows)
    show_table(frame[["Metric", "Earlier", "Later", "Change", "Status"]])
    if compact:
        return
    if len(periods) == 2:
        export = frame.assign(**{
            "Earlier Report": periods[0]["document"], "Earlier Period": periods[0]["period"],
            "Later Report": periods[1]["document"], "Later Period": periods[1]["period"],
        })
        csv_download(export, "Export comparison CSV", "report_comparison.csv")
        with st.expander("Inspect comparison evidence"):
            number = st.selectbox("Metric", range(len(rows)), format_func=lambda index: rows[index]["Metric"])
            row = rows[number]
            for side, period in zip(("Earlier", "Later"), periods):
                evidence = row.get(f"{side} Evidence")
                if evidence:
                    st.caption(f"{period['document']} · Page {row[f'{side} Page']}")
                    st.text_area(f"{side} source excerpt", evidence, height=115, disabled=True)
            if row.get("Later Commentary"):
                st.caption(f"{periods[1]['document']} · Page {row['Later Commentary Page']}")
                st.text_area("Related management commentary", row["Later Commentary"], height=140, disabled=True)


def overview(documents):
    st.header("Overview")
    st.caption(f"{len(documents)} {'report' if len(documents) == 1 else 'reports'} · "
               f"{sum(doc['page_count'] for doc in documents)} pages with text")
    summary = build_business_summary(documents)
    if any(doc["sentiment_rows"] for doc in documents):
        st.write(summary["headline"])
    if len(documents) == 2:
        st.subheader("Financial comparison")
        show_comparison_table(compare_documents(documents), compact=True)
    elif len(documents) > 2:
        st.caption("Choose two reports in Compare to review financial changes.")
    show_metric_mentions(documents)
    show_sentiment(documents)
    signals = [
        (title, summary[key])
        for title, key in (("Risk and cost signals", "risk_signals"), ("Growth and investment signals", "positive_signals"))
        if summary[key]
    ]
    if signals:
        st.subheader("Key passages")
        sources = {
            row["sentence"]: row for doc in reversed(documents) for row in reversed(doc["sentiment_rows"])
        }
        for group, (title, sentences) in enumerate(signals):
            st.markdown(f"**{title}**")
            for index, sentence in enumerate(sentences[:2]):
                row = sources[sentence]
                source_passage(
                    row["document"], row["page"], sentence,
                    key=f"signal_{group}_{index}", detail=row["sentiment"].title(),
                )


def document_library(documents):
    st.header("Documents")
    show_table(pd.DataFrame([
        {
            "Report": doc["name"],
            "Period": (doc.get("report_context") or {}).get("period") or "Not verified",
            "Pages with text": f"{doc['page_count']} / {doc.get('source_page_count', doc['page_count'])}",
        }
        for doc in documents
    ]))
    report, page = st.columns(2)
    names = [doc["name"] for doc in documents]
    index = report.selectbox("Report", range(len(documents)), format_func=names.__getitem__)
    document = documents[index]
    if document.get("truncated"):
        st.caption("The selected report exceeded the page limit set for this analysis.")
    pages = document["pages"]
    picked = page.selectbox("Source page", range(len(pages)), format_func=lambda i: f"Page {pages[i]['page']}")
    st.text_area("Extracted source text", pages[picked]["text"], height=365, disabled=True)


def compare(documents):
    st.header("Compare")
    if len(documents) < 2:
        st.info("Analyze at least two reports to compare periods.")
        return
    first, second = st.columns(2)
    names = [doc["name"] for doc in documents]
    left = first.selectbox("Report A", range(len(documents)), format_func=names.__getitem__)
    right = second.selectbox("Report B", range(len(documents)), index=len(documents) - 1, format_func=names.__getitem__)
    if left == right:
        st.info("Select two different reports.")
        return
    result = compare_documents([documents[left], documents[right]])
    if result.get("comparison_note"):
        st.caption(result["comparison_note"])
    st.subheader("Financial metrics")
    show_comparison_table(result)
    with st.expander("Sentiment and recurring terms"):
        show_table(pd.DataFrame(result["sentiment"]))
        for theme in result["themes"]:
            st.write(theme)


def ask(documents):
    st.header("Ask FinTrace")
    with st.form("search"):
        question = st.text_input("Question", placeholder="What does management say about operating costs?")
        with st.expander("Search settings"):
            mode = st.radio("Retrieval method", ["TF-IDF", "MiniLM"], horizontal=True)
            st.caption(f"MiniLM uses a cosine similarity cutoff of {MIN_DENSE_SIMILARITY:.2f} to filter weak matches.")
        submitted = st.form_submit_button("Find evidence", type="primary", icon=":material/search:")
    if submitted:
        state.search_result = None
        if not question.strip():
            st.warning("Enter a question to search the reports.")
        else:
            with st.spinner("Searching reports…"):
                try:
                    if state.evidence_index is None:
                        state.evidence_index = EvidenceIndex(documents)
                    items = state.evidence_index.retrieve(question.strip(), use_embeddings=mode == "MiniLM")
                    state.search_result = {"question": question.strip(), "method": mode, "items": items}
                except Exception as exc:
                    st.error(f"Evidence search failed. {exc}")
                    if mode == "MiniLM":
                        st.caption("Select TF-IDF in Search settings to search with the baseline.")
    result = state.search_result
    if result is None:
        return
    if not result["items"]:
        st.info("No matching passages were found.")
        return
    st.subheader("Source evidence")
    st.caption(f"{result['question']} · {result['method']} retrieval")
    best = result["items"][0]
    st.text_area("Top matching passage", best["text"], height=180, disabled=True)
    st.caption(f"{best['document']} · Page {best['page']} · Similarity {best['score']:.3f}")
    for index, item in enumerate(result["items"][1:]):
        source_passage(
            item["document"], item["page"], item["text"],
            key=f"search_passage_{index}", detail=f"Similarity {item['score']:.3f}",
        )


def evaluation():
    st.header("Evaluation")
    results_dir = ROOT / "results"
    colab_results = results_dir / "colab_t4" / "classification_results.csv"
    path = colab_results if colab_results.is_file() else results_dir / "classification_results.csv"
    if not path.is_file():
        st.info("Measured classification results will appear here once the CSE472 notebook exports them.")
        return
    try:
        results = pd.read_csv(path)
    except (OSError, ValueError) as exc:
        st.error(f"Unable to read the experiment results. {exc}")
        return
    if results.empty:
        st.info("The results file contains no completed experiments.")
        return
    if path == colab_results:
        st.caption("Colab T4 run · Held-out classification results")
    measurements = [field for field in ("accuracy", "macro_precision", "macro_recall", "macro_f1") if field in results]
    displayed = results.copy()
    displayed[measurements] = displayed[measurements].round(4)
    show_table(displayed)
    csv_download(results, "Export evaluation CSV", "classification_results.csv")
    plots = {
        label: path.parent / filename
        for label, filename in {
            "Word2Vec CBOW PCA": "word2vec_cbow_pca.png",
            "Word2Vec Skip-Gram PCA": "word2vec_skip_gram_pca.png",
            "BiLSTM training curves": "bilstm_training.png",
            "BiLSTM confusion matrix": "bilstm_confusion.png",
            "TF-IDF confusion matrix": "tfidf_confusion.png",
            "DistilBERT training curves": "distilbert_training.png",
            "DistilBERT confusion matrix": "distilbert_confusion.png",
        }.items()
        if (path.parent / filename).is_file()
    }
    if plots:
        with st.expander("Experiment plots"):
            plot = st.selectbox("Plot", list(plots))
            st.image(str(plots[plot]))


page = state.navigation

for error in state.analysis_errors:
    st.error(error)

if state.demo_mode and state.documents and page != "Evaluation":
    st.info("Sample workspace · Fictional Northstar Technologies reports")
elif page != "Evaluation" and any(
    doc.get("report_context", {}).get("basis") == "Synthetic quarterly report" for doc in state.documents
):
    st.info("This workspace includes fictional demonstration reports.")

if page == "Evaluation":
    evaluation()
elif not state.documents:
    st.header("Analyze reports")
    st.write("Compare financial reports and trace changes to the original source passages.")
    with st.container(border=True):
        report_controls()
else:
    if page == "Overview":
        overview(state.documents)
    elif page == "Documents":
        document_library(state.documents)
        st.subheader("Manage reports")
        st.caption("Analyzing a new selection replaces the active workspace.")
        report_controls()
    elif page == "Compare":
        compare(state.documents)
    elif page == "Ask FinTrace":
        ask(state.documents)

