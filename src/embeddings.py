"""Embeddings with a local, dependency-free fallback.

Default backend: TF-IDF vectors computed in pure Python. This is not a
neural embedding, but it is a solid lexical retriever, it runs anywhere
with zero installs and no API key, and it keeps the demo honest: clone,
run, see retrieval + citations work.

Production swap-in points (same interface, `embed(texts) -> list[vector]`):
  - sentence-transformers (local neural embeddings, e.g. multilingual MiniLM)
  - OpenAI / Cohere / Voyage embedding APIs
  - a vector store such as FAISS or pgvector for larger corpora
The retriever only relies on cosine similarity, so swapping the backend
does not change the rest of the pipeline.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

# Small FR/EN stopword set; accent folding below makes "livraison" match
# "Livraison" and "délai" match "delai".
STOPWORDS = {
    "le", "la", "les", "de", "des", "du", "un", "une", "et", "est", "en",
    "au", "aux", "pour", "par", "sur", "avec", "dans", "qui", "que", "quoi",
    "comment", "quand", "quel", "quelle", "quels", "quelles", "je", "vous",
    "nous", "il", "elle", "ce", "cette", "ces", "mon", "ma", "mes", "votre",
    "vos", "the", "a", "an", "and", "is", "are", "in", "on", "for", "to",
    "of", "with", "how", "what", "when", "where", "which", "can", "i", "you",
    "my", "your", "do", "does", "it", "this", "that",
}

_TOKEN = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> str:
    """Lowercase + strip accents so FR text matches with or without them."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(normalize(text)) if t not in STOPWORDS]


class TfidfEmbedder:
    """Fit on a corpus, then embed documents and queries into TF-IDF space."""

    def __init__(self) -> None:
        self.idf: dict[str, float] = {}

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        n = len(texts)
        doc_freq: Counter[str] = Counter()
        for text in texts:
            doc_freq.update(set(tokenize(text)))
        self.idf = {
            term: math.log((1 + n) / (1 + df)) + 1.0
            for term, df in doc_freq.items()
        }
        return self

    def embed_one(self, text: str) -> dict[str, float]:
        counts = Counter(tokenize(text))
        vector = {
            term: (1 + math.log(count)) * self.idf.get(term, 0.0)
            for term, count in counts.items()
            if term in self.idf
        }
        norm = math.sqrt(sum(v * v for v in vector.values()))
        if norm:
            vector = {term: v / norm for term, v in vector.items()}
        return vector

    def embed(self, texts: list[str]) -> list[dict[str, float]]:
        return [self.embed_one(t) for t in texts]


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    """Cosine similarity of two L2-normalised sparse vectors."""
    if len(a) > len(b):
        a, b = b, a
    return sum(weight * b.get(term, 0.0) for term, weight in a.items())
