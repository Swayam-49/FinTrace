from __future__ import annotations

from functools import cached_property, lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


MIN_DENSE_SIMILARITY = 0.25


@lru_cache(maxsize=1)
def _load_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


class EvidenceIndex:
    """Cache passage representations for a single workspace."""

    def __init__(self, documents: list[dict]):
        self._chunks = [
            chunk
            for document in documents
            for chunk in document["chunks"]
            if chunk["text"].strip()
        ]
        self._texts = [chunk["text"] for chunk in self._chunks]

    @cached_property
    def _sparse_passages(self):
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, stop_words="english")
        try:
            matrix = vectorizer.fit_transform(self._texts)
        except ValueError as exc:
            if "empty vocabulary" not in str(exc):
                raise
            return None
        return vectorizer, matrix

    @cached_property
    def _dense_passages(self):
        return _load_embedding_model().encode(
            self._texts, normalize_embeddings=True, show_progress_bar=False
        )

    def retrieve(self, question: str, use_embeddings: bool = False, top_k: int = 5) -> list[dict]:
        question = question.strip()
        if not question or not self._chunks or top_k <= 0:
            return []

        if use_embeddings:
            query_vector = _load_embedding_model().encode(
                [question], normalize_embeddings=True, show_progress_bar=False
            )[0]
            scores = self._dense_passages @ query_vector
            # Cosine similarity is a ranking signal. This cutoff is a relevance heuristic.
            threshold = MIN_DENSE_SIMILARITY
        else:
            if self._sparse_passages is None:
                return []
            vectorizer, matrix = self._sparse_passages
            query_vector = vectorizer.transform([question])
            scores = cosine_similarity(query_vector, matrix).ravel()
            threshold = 0.0

        results = []
        for index in np.argsort(-scores, kind="stable")[:top_k]:
            score = float(scores[index])
            if score <= threshold:
                break
            chunk = self._chunks[index]
            results.append({
                "document": chunk["document"],
                "page": chunk["page"],
                "text": chunk["text"],
                "score": score,
            })
        return results


def retrieve_evidence(question: str, documents: list[dict], use_embeddings: bool = False, top_k: int = 5) -> list[dict]:
    return EvidenceIndex(documents).retrieve(question, use_embeddings=use_embeddings, top_k=top_k)
