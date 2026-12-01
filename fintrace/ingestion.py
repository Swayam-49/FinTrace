from __future__ import annotations

import re
from textwrap import wrap

import pymupdf


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9₹$])|\n\s*\n", text)
    return [piece.strip() for piece in pieces if piece.strip()]


def make_chunks(text: str, document: str, page: int, max_chars: int = 850) -> list[dict]:
    sentences = [
        part
        for sentence in split_sentences(text)
        for part in wrap(sentence, width=max_chars, break_long_words=False, break_on_hyphens=False)
    ]
    chunks = []
    current = []
    current_length = 0
    for sentence in sentences:
        if current and current_length + 1 + len(sentence) > max_chars:
            chunks.append({"document": document, "page": page, "text": " ".join(current)})
            current = []
            current_length = 0
        current.append(sentence)
        current_length += len(sentence) + (1 if len(current) > 1 else 0)
    if current:
        chunks.append({"document": document, "page": page, "text": " ".join(current)})
    return chunks


def load_document(file_bytes: bytes, filename: str, max_pages: int = 250) -> dict:
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    pages = []
    if suffix == "pdf":
        try:
            with pymupdf.open(stream=file_bytes, filetype="pdf") as pdf:
                if pdf.is_encrypted:
                    raise ValueError(f"{filename} is password-protected.")
                source_page_count = len(pdf)
                for page_index in range(min(max_pages, source_page_count)):
                    text = clean_text(pdf[page_index].get_text("text"))
                    if text:
                        pages.append({"page": page_index + 1, "text": text})
        except pymupdf.FileDataError as exc:
            raise ValueError(f"{filename} is empty or is not a readable PDF.") from exc
    elif suffix == "txt":
        segments = file_bytes.decode("utf-8-sig", errors="replace").split("\f")
        source_page_count = len(segments)
        for index, segment in enumerate(segments[:max_pages]):
            text = clean_text(segment)
            if text:
                pages.append({"page": index + 1, "text": text})
    else:
        raise ValueError("Only PDF and TXT documents are supported.")
    chunks = []
    for page in pages:
        chunks.extend(make_chunks(page["text"], filename, page["page"]))
    if not chunks:
        raise ValueError(f"No searchable text was extracted from {filename}. It may be a scanned PDF; OCR is not included in this MVP.")
    return {
        "name": filename,
        "pages": pages,
        "page_count": len(pages),
        "source_page_count": source_page_count,
        "truncated": source_page_count > max_pages,
        "chunks": chunks,
    }
