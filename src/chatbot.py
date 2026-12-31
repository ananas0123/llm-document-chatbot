"""Retrieval + grounded answering with citations.

Pipeline: documents -> chunks -> TF-IDF embeddings (local fallback) ->
cosine retrieval -> answer composed ONLY from the retrieved chunks, with
a citation per source. If retrieval confidence is too low, the bot says
it does not know instead of inventing an answer. That behaviour is the
point of the demo.

Answer generation modes:
  - "extractive" (default, no API key): picks the sentences from the top
    chunks that best match the question and returns them with citations.
  - LLM mode (production): pass the same retrieved chunks to an LLM with a
    "answer only from these sources, cite them" prompt. The retrieval and
    citation layers stay identical; only the composer changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .documents import Chunk, build_chunks
from .embeddings import TfidfEmbedder, cosine, tokenize

UNKNOWN_EN = "I don't know — that information is not in the documents I have access to."
UNKNOWN_FR = "Je ne sais pas — cette information ne figure pas dans les documents auxquels j'ai accès."

_SENTENCE = re.compile(r"[^.!?\n]+[.!?]")


@dataclass
class Answer:
    text: str
    citations: list[str]
    confidence: float
    chunks: list[Chunk]


class DocumentChatbot:
    def __init__(self, docs_folder: str | Path, min_confidence: float = 0.08):
        self.chunks = build_chunks(docs_folder)
        self.embedder = TfidfEmbedder().fit([c.text for c in self.chunks])
        self.vectors = self.embedder.embed([c.text for c in self.chunks])
        self.min_confidence = min_confidence

    def retrieve(self, question: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        query_vec = self.embedder.embed_one(question)
        scored = [
            (chunk, cosine(query_vec, vec))
            for chunk, vec in zip(self.chunks, self.vectors)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [(c, s) for c, s in scored[:top_k] if s > 0]

    def answer(self, question: str, top_k: int = 3) -> Answer:
        results = self.retrieve(question, top_k=top_k)
        french = _looks_french(question)
        if not results or results[0][1] < self.min_confidence:
            return Answer(
                text=UNKNOWN_FR if french else UNKNOWN_EN,
                citations=[],
                confidence=results[0][1] if results else 0.0,
                chunks=[],
            )

        query_terms = set(tokenize(question))
        picked: list[str] = []
        used: list[Chunk] = []
        for chunk, _score in results:
            sentences = _SENTENCE.findall(chunk.text.replace("\n", " "))
            scored_sentences = sorted(
                (s.strip() for s in sentences),
                key=lambda s: len(query_terms & set(tokenize(s))),
                reverse=True,
            )
            relevant = [
                s for s in scored_sentences
                if query_terms & set(tokenize(s))
            ]
            if relevant:
                picked.extend(relevant[:2])
                used.append(chunk)
            if len(picked) >= 3:
                break
        if not picked:  # fall back to the top chunk verbatim
            picked = [results[0][0].text.strip()]
            used = [results[0][0]]

        citations = [c.citation for c in used]
        text = " ".join(picked)
        text += "\n\nSources: " + ", ".join(f"[{c}]" for c in citations)
        return Answer(
            text=text,
            citations=citations,
            confidence=results[0][1],
            chunks=used,
        )


def _looks_french(text: str) -> bool:
    markers = {"le", "la", "les", "de", "des", "comment", "quel", "quelle",
               "quand", "pour", "avec", "est", "sont", "livraison", "retour"}
    return bool(markers & set(re.findall(r"[a-zàâéèêîôûç]+", text.lower())))
