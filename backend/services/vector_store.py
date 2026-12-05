"""Reusable in-memory vector store supporting cosine similarity and TF-IDF keyword search."""

from dataclasses import dataclass, field
import re
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.services.embedding_service import generate_embeddings


@dataclass
class VectorRecord:
    """Single item stored in the in-memory vector store."""

    item_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    """Internal search result from semantic or keyword retrieval."""

    record: VectorRecord
    score: float
    matched_terms: list[str] = field(default_factory=list)


def _tokenize_keywords(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens excluding English stop words."""
    tokens = set(re.findall(r"[a-z0-9]{2,}", text.lower()))
    return tokens - set(ENGLISH_STOP_WORDS)


class InMemoryVectorStore:
    """Simple in-memory vector and keyword index backed by NumPy and scikit-learn."""

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name
        self._records: list[VectorRecord] = []
        self._embeddings: np.ndarray | None = None

    @property
    def count(self) -> int:
        """Return number of indexed records."""
        return len(self._records)

    @property
    def dimensions(self) -> int:
        """Return embedding dimensionality, or 0 if empty."""
        if self._embeddings is None or self._embeddings.size == 0:
            return 0
        return int(self._embeddings.shape[1])

    @property
    def records(self) -> list[VectorRecord]:
        """Return shallow copy of stored records."""
        return list(self._records)

    def clear(self) -> None:
        """Remove all stored records and vectors."""
        self._records = []
        self._embeddings = None

    def add_records(
        self,
        records: list[VectorRecord],
        replace: bool = False,
    ) -> int:
        """Embed and store records in memory. Returns number of added records."""
        if not records:
            raise ValueError("At least one record must be provided for ingestion.")

        texts = [rec.text for rec in records]
        new_vectors = generate_embeddings(
            texts,
            model_name=self._model_name,
            normalize=True,
        )

        if replace or self._embeddings is None:
            self._records = list(records)
            self._embeddings = new_vectors
        else:
            self._records.extend(records)
            self._embeddings = np.vstack([self._embeddings, new_vectors])

        return len(records)

    def semantic_search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        """Retrieve Top-K records ranked by cosine similarity to the query embedding."""
        if not query or not query.strip():
            raise ValueError("Search query must not be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if self._embeddings is None or not self._records:
            return []

        query_vec = generate_embeddings(
            [query.strip()],
            model_name=self._model_name,
            normalize=True,
        )
        scores = cosine_similarity(query_vec, self._embeddings)[0]
        limit = min(top_k, len(self._records))
        top_indices = np.argsort(scores)[::-1][:limit]

        return [
            SearchHit(
                record=self._records[int(idx)],
                score=round(float(scores[int(idx)]), 4),
            )
            for idx in top_indices
        ]

    def keyword_search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        """Retrieve Top-K records using TF-IDF cosine similarity and exact term overlap."""
        if not query or not query.strip():
            raise ValueError("Search query must not be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not self._records:
            return []

        corpus = [rec.text for rec in self._records]
        vectorizer = TfidfVectorizer(stop_words="english")
        try:
            doc_matrix = vectorizer.fit_transform(corpus)
            query_vec = vectorizer.transform([query.strip()])
        except ValueError:
            return []

        scores = cosine_similarity(query_vec, doc_matrix)[0]
        query_terms = _tokenize_keywords(query)

        non_zero_indices = [idx for idx, s in enumerate(scores) if s > 0.0]
        non_zero_indices.sort(key=lambda idx: float(scores[idx]), reverse=True)

        hits: list[SearchHit] = []
        for idx in non_zero_indices[:top_k]:
            rec = self._records[idx]
            doc_terms = _tokenize_keywords(rec.text)
            matched = sorted(query_terms & doc_terms)
            hits.append(
                SearchHit(
                    record=rec,
                    score=round(float(scores[idx]), 4),
                    matched_terms=matched,
                )
            )
        return hits
