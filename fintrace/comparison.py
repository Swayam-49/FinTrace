from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal


AMOUNT = r"-?(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+)(?:\.\d+)?"
VALUE = re.compile(
    rf"(?P<currency>₹|Rs\.?|INR|\$|USD|€|EUR|£|GBP)?\s*"
    rf"(?P<number>{AMOUNT})\s*(?P<scale>%|percent|billion|million|crore|lakh|mn|bn)?",
    re.IGNORECASE,
)
CURRENCIES = {"₹": "INR", "rs": "INR", "rs.": "INR", "$": None, "€": "EUR", "£": "GBP"}
SCALES = {"%": "percent", "mn": "million", "bn": "billion"}
DEMO_HEADING = re.compile(
    r"^FICTIONAL DEMONSTRATION REPORT\s+—\s+(?P<company>[^—]+)\s+—\s+Q(?P<quarter>[1-4])\s+FY(?P<year>\d{4})$",
    re.IGNORECASE | re.MULTILINE,
)
DEMO_VALUES = {
    "Net Profit": rf"Net profit after tax was (?P<value>INR {AMOUNT} crore)\.",
    "Operating Margin": rf"Operating margin was (?P<value>{AMOUNT} (?:percent|%))\.",
    "Announced Capital Expenditure": rf"announced capital expenditure of (?P<value>INR {AMOUNT} crore) to (?:expand|accelerate)\b",
    "Research And Development": rf"Research and development spending increased to (?P<value>INR {AMOUNT} crore) as the company\b",
}
REPORT_DATE = r"(?:March|June|September|December)\s+(?:30|31),\s+\d{4}"
QUARTER_HEADING = re.compile(rf"\bFor the quarter ended (?P<date>{REPORT_DATE})", re.IGNORECASE)
CUMULATIVE_HEADING = re.compile(r"\bFor the (?:six|nine|twelve) months ended\b", re.IGNORECASE)
INFOSYS_VALUES = {
    "Revenue": rf"(?m)^Reported revenues at (?P<value>₹\s*{AMOUNT} crore)(?=[,;]|$)",
    "Operating Margin": rf"(?m)^Operating margin (?:at|was stable at) (?P<value>{AMOUNT}\s*%)(?=[,;]|$)",
    "Basic Earnings Per Share": rf"(?m)^Basic EPS at (?P<value>₹\s*{AMOUNT})(?=[,;])",
    "Free Cash Flow": rf"(?m)^FCF at (?P<value>₹\s*{AMOUNT} crore)(?=[,;]|$)",
}
INFOSYS_STATEMENT = re.compile(
    r"Infosys Limited and Subsidiaries\b.*?"
    r"Condensed Consolidated Statement of Comprehensive Income under IFRS for:\s*"
    r"\(\s*In ₹ crore except per equity share data\)\s*Particulars\s*",
    re.IGNORECASE | re.DOTALL,
)
STATEMENT_PERIOD = re.compile(rf"(?P<months>3|6|9|12) months ended (?P<date>{REPORT_DATE})\s+", re.IGNORECASE)
STATEMENT_ROWS = {
    "Cost Of Sales": "Cost of sales",
    "Operating Expenses": "Total operating expenses",
    "Operating Profit": "Operating profit",
    "Net Profit": r"Net profit \(after non-controlling interests\)",
}
COMMENTARY_TERMS = {
    "Revenue": r"\brevenue growth\b",
    "Operating Margin": r"\b(?:operating|stable|resilient) margins?\b|\bpressure on margins?\b",
    "Operating Expenses": r"\b(?:cost|operational efficiency|operating expenses)\b",
    "Free Cash Flow": r"\bfree cash flow\b",
}


def parse_metric_value(raw: str) -> tuple[Decimal | None, str | None, str | None]:
    """Parse a single displayed value while retaining the reported unit scale."""
    text = raw.strip()
    accounting_negative = text.startswith("(") and text.endswith(")")
    if accounting_negative:
        text = text[1:-1].strip()
    match = VALUE.fullmatch(text)
    if not match:
        return None, None, None
    number = Decimal(match["number"].replace(",", ""))
    if accounting_negative:
        number = -abs(number)
    currency = match["currency"].lower() if match["currency"] else None
    scale = match["scale"].lower() if match["scale"] else "ones"
    return number, CURRENCIES.get(currency, currency.upper() if currency else None), SCALES.get(scale, scale)


def _verified_metric(label: str, raw: str, evidence: str, page: int, context: dict) -> dict | None:
    number, currency, scale = parse_metric_value(raw)
    if number is None or (currency is None and scale != "percent"):
        return None
    return {
        "Metric": label,
        "Extracted value (raw)": raw,
        "Value": number,
        "Currency": currency,
        "Scale": scale,
        "Company": context["company"],
        "Period": context["period"],
        "Basis": context["basis"],
        "Document": context["document"],
        "Page": page,
        "Evidence context": evidence,
        "Status": "Verified",
    }


def _matched_values(text: str, patterns: dict[str, str], page: int, context: dict) -> dict:
    metrics = {}
    for label, pattern in patterns.items():
        matches = list(re.finditer(pattern, text, re.IGNORECASE))
        if len(matches) != 1:
            continue
        match = matches[0]
        row = _verified_metric(label, match["value"], match.group(), page, context)
        if row:
            metrics[label] = row
    return metrics


def _infosys_statement_metrics(pages: list[dict], first_page: int, date_text: str, context: dict) -> dict:
    statement_page = next((page for page in pages if page["page"] == first_page + 6), None)
    if not statement_page:
        return {}
    raw = statement_page["text"]
    text = " ".join(raw.split())
    statement = INFOSYS_STATEMENT.search(text)
    if not statement:
        return {}

    tail = text[statement.end():]
    periods = []
    while match := STATEMENT_PERIOD.match(tail):
        periods.append((match["months"], match["date"]))
        tail = tail[match.end():]
    counts = [months for months, _ in periods]
    if counts not in (["3", "3"], ["3", "3", "6", "6"]) or periods[0] != ("3", date_text):
        return {}

    # The supported report stores each row label on its own line followed by one line per column.
    metrics = {}
    for label, row_label in STATEMENT_ROWS.items():
        row_pattern = rf"^[ \t]*{row_label}[ \t]*\n[ \t]*(?P<value>{AMOUNT})[ \t]*$"
        row_pattern += rf"(?:\n[ \t]*{AMOUNT}[ \t]*$){{{len(periods) - 1}}}"
        row_pattern += rf"(?!\n[ \t]*{AMOUNT}[ \t]*$)"
        matches = list(re.finditer(row_pattern, raw, re.IGNORECASE | re.MULTILINE))
        if len(matches) != 1:
            continue
        match = matches[0]
        row = _verified_metric(label, f"₹{match['value']} crore", match.group().strip(), statement_page["page"], context)
        if row:
            metrics[label] = row
    return metrics


def get_report_context(document: dict) -> tuple[dict, dict]:
    """Recognize reporting scope only in supported, explicitly headed source layouts."""
    context = {"document": document["name"], "company": None, "period": None, "basis": None, "order": None}
    pages = document.get("pages", [])
    if not pages:
        return context, {}

    first_page = pages[0]
    demo = DEMO_HEADING.match(first_page["text"])
    if demo:
        report_text = " ".join(first_page["text"].split())
        quarter = int(demo["quarter"])
        year = int(demo["year"])
        ordinal = ("first", "second", "third", "fourth")[quarter - 1]
        context.update(
            company=demo["company"].strip().title(), period=f"Q{quarter} FY{year}",
            basis="Synthetic quarterly report", order=(year, quarter), report_page=first_page["page"],
        )
        patterns = {
            **DEMO_VALUES,
            "Revenue": rf"reported revenue of (?P<value>INR {AMOUNT} crore) for the {ordinal} quarter\.",
        }
        return context, _matched_values(report_text, patterns, first_page["page"], context)

    for page in pages:
        report_text = " ".join(page["text"].split())
        if not re.search(r"\bIFRS\s*[–—-]\s*INR\s+Press Release\b", report_text, re.IGNORECASE):
            continue
        if not re.search(r"\bInfosys Limited\s*[–—-]\s*Press Release Page 1 of \d+\b", report_text, re.IGNORECASE):
            continue
        heading = QUARTER_HEADING.search(report_text)
        if not heading:
            continue
        date_text = heading["date"]
        try:
            period_end = datetime.strptime(date_text, "%B %d, %Y").date()
        except ValueError:
            continue
        quarter_text = CUMULATIVE_HEADING.split(report_text[heading.end():], maxsplit=1)[0]
        bullets = [fragment.strip() for fragment in quarter_text.split("•")[1:]]
        if not bullets:
            continue
        # Only the first quarterly highlights follow this heading in the INR release.
        quarterly_highlights = "\n".join(bullets[:5])
        context.update(
            company="Infosys Limited", period=f"Quarter ended {date_text}",
            basis="IFRS INR quarterly press release", order=(period_end.year, period_end.month),
            report_page=page["page"],
        )
        consolidated_context = {**context, "basis": "IFRS consolidated quarterly results"}
        statement_metrics = _infosys_statement_metrics(pages, page["page"], date_text, consolidated_context)
        if not statement_metrics:
            return context, {}
        highlights = _matched_values(quarterly_highlights, INFOSYS_VALUES, page["page"], consolidated_context)
        return consolidated_context, {**highlights, **statement_metrics}
    return context, {}


def _unique_candidates(document: dict) -> dict:
    candidates = {}
    for row in document.get("metrics", []):
        raw = row["Extracted value (raw)"]
        if raw and raw != "Not confidently parsed":
            candidates.setdefault(row["Metric"], {}).setdefault(raw, row)
    return {label: next(iter(rows.values())) for label, rows in candidates.items() if len(rows) == 1}


def _change(earlier: dict, later: dict) -> str:
    delta = later["Value"] - earlier["Value"]
    if earlier["Scale"] == "percent":
        return f"{delta:+.2f} pp"
    if earlier["Value"] <= 0:
        return "Unavailable (earlier value is zero or negative)"
    return f"{100 * delta / earlier['Value']:+.2f}%"


def _management_commentary(document: dict, context: dict) -> list[str]:
    page = next((page for page in document.get("pages", []) if page["page"] == context.get("report_page")), None)
    if not page:
        return []
    text = " ".join(page["text"].split())
    if context["basis"] == "Synthetic quarterly report":
        pattern = r"\bManagement (?:stated that|expects) [^.]{1,500}\."
    else:
        pattern = r"“[^”]{1,650}”\s*,?\s*said [A-Z][A-Za-z .'-]+, (?:CFO|CEO and MD)\."
    return re.findall(pattern, text)


def build_metric_comparison(documents: list[dict]) -> tuple[list[dict], list[dict], str]:
    if len(documents) < 2:
        return [], [], "Choose two reports to compare."

    reports = [(document, *get_report_context(document)) for document in (documents[0], documents[-1])]
    if all(report[1]["order"] for report in reports):
        reports.sort(key=lambda report: report[1]["order"])
    (earlier_document, earlier_context, earlier_metrics), (later_document, later_context, later_metrics) = reports
    earlier_raw, later_raw = _unique_candidates(earlier_document), _unique_candidates(later_document)
    comparable_reports = bool(
        earlier_context["order"] and later_context["order"]
        and earlier_context["order"] != later_context["order"]
        and earlier_context["company"] == later_context["company"]
        and earlier_context["basis"] == later_context["basis"]
    )
    labels = (set(earlier_metrics) | set(earlier_raw)) & (set(later_metrics) | set(later_raw))
    commentary = _management_commentary(later_document, later_context) if comparable_reports else []
    rows = []
    for label in sorted(labels):
        earlier = earlier_metrics.get(label) or earlier_raw[label]
        later = later_metrics.get(label) or later_raw[label]
        comparable_values = (
            comparable_reports and label in earlier_metrics and label in later_metrics
            and earlier["Currency"] == later["Currency"] and earlier["Scale"] == later["Scale"]
        )
        terms = COMMENTARY_TERMS.get(label)
        related = None
        if comparable_values and terms:
            related = next((quote for quote in commentary if re.search(terms, quote, re.IGNORECASE)), None)
        rows.append({
            "Metric": label,
            "Earlier": earlier["Extracted value (raw)"],
            "Later": later["Extracted value (raw)"],
            "Change": _change(earlier, later) if comparable_values else "Unavailable",
            "Status": "Verified" if comparable_values else "Not verified",
            "Earlier Page": earlier["Page"],
            "Later Page": later["Page"],
            "Earlier Evidence": earlier["Evidence context"],
            "Later Evidence": later["Evidence context"],
            "Later Commentary": related,
            "Later Commentary Page": later_context["report_page"] if related else None,
        })

    periods = [{key: context[key] for key in ("document", "company", "period", "basis")} for _, context, _ in reports]
    if any(row["Status"] == "Verified" for row in rows):
        note = "Changes are calculated from comparable quarterly values in the cited sources."
    elif comparable_reports:
        note = "No shared metric values could be verified with the same definition, currency and unit scale."
    else:
        note = "Changes require distinct periods for the same company and reporting basis. Review the source passages."
    return rows, periods, note
