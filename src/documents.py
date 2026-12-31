"""Document loading and chunking.

Reads .txt / .md files from a folder and splits them into overlapping
chunks that keep their source file name, so every answer can cite where
it came from.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    text: str
    source: str          # file name the chunk came from
    index: int           # chunk number inside that file

    @property
    def citation(self) -> str:
        return f"{self.source}#{self.index}"


def load_documents(folder: str | Path) -> dict[str, str]:
    """Return {file_name: text} for every .txt/.md file in *folder*."""
    folder = Path(folder)
    docs: dict[str, str] = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in {".txt", ".md"} and path.is_file():
            text = path.read_text(encoding="utf-8")
            # Drop markdown headings: they pollute extractive answers.
            text = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
            docs[path.name] = text
    if not docs:
        raise FileNotFoundError(f"No .txt/.md documents found in {folder}")
    return docs


def chunk_text(text: str, max_chars: int = 600, overlap: int = 120) -> list[str]:
    """Split *text* into chunks of at most *max_chars*, preferring paragraph
    and sentence boundaries, with a small overlap so context is not cut."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 2 <= max_chars:
            current = f"{current}\n\n{para}" if current else para
            continue
        if current:
            chunks.append(current)
        # A single paragraph longer than the limit is hard-split with overlap.
        while len(para) > max_chars:
            chunks.append(para[:max_chars])
            para = para[max_chars - overlap:]
        current = para
    if current:
        chunks.append(current)
    return chunks


def build_chunks(folder: str | Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for name, text in load_documents(folder).items():
        for i, piece in enumerate(chunk_text(text)):
            chunks.append(Chunk(text=piece, source=name, index=i))
    return chunks
