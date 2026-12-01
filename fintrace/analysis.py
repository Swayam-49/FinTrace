from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

from fintrace.comparison import build_metric_comparison, get_report_context, parse_metric_value

POSITIVE_TERMS = {
    "growth", "grew", "increase", "increased", "improved", "strong", "stronger", "profit", "profitable",
    "positive", "expansion", "record", "resilient", "outperformed", "higher", "accelerated", "recovery",
}
NEGATIVE_TERMS = {
    "decline", "declined", "decrease", "decreased", "loss", "losses", "weak", "weaker", "negative",
    "risk", "risks", "pressure", "pressures", "uncertain", "uncertainty", "challenging", "impairment",
    "inflation", "slower", "lower", "reduced", "adverse", "volatility", "debt",
}
RISK_TERMS = ["margin pressure", "cost increase", "higher costs", "regulatory risk", "supply chain", "uncertainty", "declining demand", "cash flow pressure", "debt", "litigation", "competition"]
OPPORTUNITY_TERMS = ["revenue growth", "strong demand", "market expansion", "new market", "product launch", "investment in", "record revenue", "improved efficiency", "customer growth"]

METRIC_PATTERNS = {
    "revenue": r"(?:total\s+)?(?:operating\s+)?revenue|net\s+sales|total\s+sales",
    "net profit": r"net\s+profit|profit\s+after\s+tax|\bPAT\b",
    "operating profit": r"operating\s+profit|\bEBIT\b",
    "EBITDA": r"\bEBITDA\b",
    "operating margin": r"operating\s+margin",
    "net profit margin": r"net\s+profit\s+margin",
    "total debt": r"total\s+debt|borrowings",
    "capital expenditure": r"capital\s+expenditure|\bcapex\b",
    "research and development": r"research\s+and\s+development|\bR&D\b",
    "cash flow": r"cash\s+flow(?:\s+from\s+operations)?",
    "free cash flow": r"free\s+cash\s+flow|\bFCF\b",
    "AI revenue share": r"AI\s+revenues?|AI\s+as\s+a\s+%?\s+of\s+revenue",
    "earnings per share": r"basic\s+EPS|diluted\s+EPS|earnings\s+per\s+share",
}

VALUE_PATTERN = re.compile(
    r"\(?(?:₹|Rs\.?|INR|\$|USD|€|EUR|£|GBP)?\s*-?\d[\d,]*(?:\.\d+)?"
    r"\s*(?:%|percent\b|billion\b|million\b|crore\b|lakh\b|mn\b|bn\b)?\)?",
    re.IGNORECASE,
)


def _lexical_sentiment(text: str) -> tuple[str, float]:
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    positive = sum(token in POSITIVE_TERMS for token in tokens)
    negative = sum(token in NEGATIVE_TERMS for token in tokens)
    if positive > negative:
        return "positive", positive / max(1, len(tokens))
    if negative > positive:
        return "negative", negative / max(1, len(tokens))
    return "neutral", 0.0


@lru_cache(maxsize=1)
def _load_finbert():
    from transformers import pipeline
    import torch

    device = 0 if torch.cuda.is_available() else -1
    return pipeline("text-classification", model="ProsusAI/finbert", device=device)


def classify_sentences(chunks: list[dict], use_finbert: bool) -> tuple[list[dict], str]:
    candidates = []
    for chunk in chunks:
        for sentence in re.split(r"(?<=[.!?])\s+", chunk["text"]):
            sentence = sentence.strip()
            if len(sentence) >= 45:
                candidates.append({"document": chunk["document"], "page": chunk["page"], "sentence": sentence[:900]})
    candidates = candidates[:120]
    rows = []
    method = "Lexicon baseline"
    if use_finbert and candidates:
        try:
            model = _load_finbert()
            predictions = model([item["sentence"] for item in candidates], batch_size=8, truncation=True, max_length=256)
            for item, prediction in zip(candidates, predictions):
                rows.append({
                    "document": item["document"],
                    "page": item["page"],
                    "sentence": item["sentence"],
                    "sentiment": prediction["label"].lower(),
                    "confidence": round(float(prediction["score"]), 4),
                })
            method = "ProsusAI FinBERT"
            return rows, method
        except Exception:
            method = "Lexicon baseline (FinBERT unavailable)"
    for item in candidates:
        label, score = _lexical_sentiment(item["sentence"])
        rows.append({
            "document": item["document"],
            "page": item["page"],
            "sentence": item["sentence"],
            "sentiment": label,
            "confidence": round(float(score), 4),
        })
    return rows, method


def extract_metric_mentions(chunks: list[dict]) -> list[dict]:
    rows = []
    seen = set()
    for chunk in chunks:
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9₹$])", chunk["text"])
        for sentence in sentences:
            sentence = re.sub(r"\s+", " ", sentence).strip()
            if not sentence:
                continue
            for metric, pattern in METRIC_PATTERNS.items():
                if metric == "revenue" and re.search(r"AI\s+revenues?", sentence, re.IGNORECASE):
                    continue
                if metric == "cash flow" and re.search(r"free\s+cash\s+flow", sentence, re.IGNORECASE):
                    continue
                for match in re.finditer(pattern, sentence, flags=re.IGNORECASE):
                    value_matches = list(VALUE_PATTERN.finditer(sentence))
                    if metric in {"operating margin", "net profit margin", "AI revenue share"}:
                        preferred = [item for item in value_matches if re.search(r"%|\bpercent\b", item.group(), re.I)]
                    else:
                        preferred = [
                            item for item in value_matches
                            if re.search(r"₹|Rs\.?|INR|USD|\$|€|EUR|£|GBP|billion|million|crore|lakh|mn|bn", item.group(0), re.IGNORECASE)
                        ]
                    value_match = min(preferred, key=lambda item: abs(item.start() - match.start())) if preferred else None
                    value = value_match.group(0).strip() if value_match else "Not confidently parsed"
                    context = sentence[:500]
                    key = (chunk["document"], chunk["page"], metric, context)
                    if key in seen:
                        continue
                    seen.add(key)
                    number, currency, scale = parse_metric_value(value)
                    rows.append({
                        "Metric": metric.title(),
                        "Extracted value (raw)": value,
                        "Document": chunk["document"],
                        "Page": chunk["page"],
                        "Evidence context": context,
                        "Company": None,
                        "Period": None,
                        "Basis": None,
                        "Value": number,
                        "Currency": currency,
                        "Scale": scale,
                        "Status": "Not verified",
                    })
    return rows[:250]


def analyze_document(document: dict, use_finbert: bool = True) -> dict:
    sentiment_rows, method = classify_sentences(document["chunks"], use_finbert)
    counts = Counter(row["sentiment"] for row in sentiment_rows)
    for label in ["positive", "neutral", "negative"]:
        counts.setdefault(label, 0)
    document["sentiment_rows"] = sentiment_rows
    document["sentiment_counts"] = dict(counts)
    document["sentiment_method"] = method
    document["metrics"] = extract_metric_mentions(document["chunks"])
    report_context, verified_metrics = get_report_context(document)
    document["report_context"] = {key: value for key, value in report_context.items() if key != "order"}
    document["verified_metrics"] = list(verified_metrics.values())
    return document


def build_business_summary(documents: list[dict]) -> dict:
    totals = Counter()
    for document in documents:
        totals.update(document["sentiment_counts"])
    peak = max(totals.values(), default=0)
    leaders = [label for label in ("positive", "neutral", "negative") if totals[label] == peak]
    overall = leaders[0] if peak and len(leaders) == 1 else "mixed" if peak else "not available"
    all_sentences = [row["sentence"] for document in documents for row in document["sentiment_rows"]]
    positives = [sentence for sentence in all_sentences if any(term in sentence.lower() for term in OPPORTUNITY_TERMS)]
    risks = [sentence for sentence in all_sentences if any(term in sentence.lower() for term in RISK_TERMS)]
    positive_signals = list(dict.fromkeys(positives))[:5]
    risk_signals = list(dict.fromkeys(risks))[:5]
    if overall in {"positive", "negative", "neutral"}:
        headline = f"{overall.title()} is the most common label among the sampled sentences."
    elif overall == "mixed":
        headline = "The sampled sentences have a mixed sentiment profile."
    else:
        headline = "There were no eligible sentences for sentiment classification."
    return {"overall_sentiment": overall.title(), "headline": headline, "positive_signals": positive_signals, "risk_signals": risk_signals}


def compare_documents(documents: list[dict]) -> dict:
    sentiment = []
    for document in documents:
        counts = document["sentiment_counts"]
        total = max(1, sum(counts.values()))
        sentiment.append({
            "Document": document["name"],
            "Positive %": round(100 * counts["positive"] / total, 1),
            "Neutral %": round(100 * counts["neutral"] / total, 1),
            "Negative %": round(100 * counts["negative"] / total, 1),
        })
    term_counts = []
    for document in documents:
        text = " ".join(chunk["text"].lower() for chunk in document["chunks"])
        tokens = re.findall(r"[a-z][a-z\-]{3,}", text)
        stop = {"company", "business", "financial", "quarter", "year", "period", "reported", "including", "during", "which", "that", "with", "from", "this", "were", "have", "been", "their", "would", "could", "should", "will", "also", "more", "such", "than", "into", "other"}
        term_counts.append(Counter(token for token in tokens if token not in stop))
    if len(term_counts) >= 2:
        shared = set(term_counts[0]) & set(term_counts[-1])
        top_shared = sorted(shared, key=lambda word: (-term_counts[-1][word], word))[:8]
        themes = [f"'{word}' appears in both selected reports." for word in top_shared]
        if not themes:
            themes = ["No recurring themes were confidently identified from the extracted text."]
    else:
        themes = []
    metric_comparison, comparison_periods, comparison_note = build_metric_comparison(documents)
    return {
        "sentiment": sentiment,
        "themes": themes,
        "metric_comparison": metric_comparison,
        "comparison_periods": comparison_periods,
        "comparison_note": comparison_note,
    }
