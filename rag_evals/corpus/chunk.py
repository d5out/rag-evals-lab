"""Document chunking: fixed-size token chunking with overlap and heading-aware chunking."""

from __future__ import annotations

import re
from typing import Literal

import tiktoken
from pydantic import BaseModel

from rag_evals.corpus.fetch import Document

_ENCODING = None
_ENCODING_FAILED = False


def _get_encoding():
    global _ENCODING, _ENCODING_FAILED
    if _ENCODING is None and not _ENCODING_FAILED:
        try:
            _ENCODING = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _ENCODING_FAILED = True
    return _ENCODING


def _encode(text: str) -> list[int] | list[str]:
    enc = _get_encoding()
    if enc is not None:
        return enc.encode(text)
    return text.split()


def _decode(tokens: list[int] | list[str]) -> str:
    enc = _get_encoding()
    if enc is not None:
        return enc.decode(tokens)  # type: ignore[arg-type]
    return " ".join(tokens)  # type: ignore[arg-type]


class Chunk(BaseModel):
    """A chunk of a corpus document."""

    chunk_id: str
    doc_id: str
    title: str
    url: str
    text: str
    token_count: int
    chunk_index: int


def count_tokens(text: str) -> int:
    """Count tokens using cl100k_base (with offline whitespace fallback)."""
    return len(_encode(text))


def _fixed_chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into overlapping token windows."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    tokens = _encode(text)
    if not tokens:
        return []
    if len(tokens) <= chunk_size:
        return [text.strip()]

    step = chunk_size - chunk_overlap
    pieces: list[str] = []
    for start in range(0, len(tokens), step):
        window = tokens[start : start + chunk_size]
        decoded = _decode(window).strip()
        if decoded:
            pieces.append(decoded)
        if start + chunk_size >= len(tokens):
            break
    return pieces


_HEADING_RE = re.compile(r"(?=^#{1,4}\s+)", re.MULTILINE)


def _heading_chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text along markdown headings first, then apply fixed chunking to oversized sections."""
    sections = [s.strip() for s in _HEADING_RE.split(text) if s.strip()]
    if not sections:
        return _fixed_chunk_text(text, chunk_size, chunk_overlap)

    merged: list[str] = []
    buffer = ""
    for section in sections:
        candidate = f"{buffer}\n\n{section}".strip() if buffer else section
        if count_tokens(candidate) <= chunk_size:
            buffer = candidate
        else:
            if buffer:
                merged.append(buffer)
                buffer = ""
            if count_tokens(section) <= chunk_size:
                buffer = section
            else:
                merged.extend(_fixed_chunk_text(section, chunk_size, chunk_overlap))
    if buffer:
        merged.append(buffer)
    return merged


def chunk_document(
    doc: Document,
    strategy: Literal["fixed", "heading"] = "fixed",
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    """Chunk a single document into Chunk objects."""
    if strategy == "heading":
        pieces = _heading_chunk_text(doc.text, chunk_size, chunk_overlap)
    else:
        pieces = _fixed_chunk_text(doc.text, chunk_size, chunk_overlap)

    chunks: list[Chunk] = []
    for idx, piece in enumerate(pieces):
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}_c{idx:03d}",
                doc_id=doc.doc_id,
                title=doc.title,
                url=doc.url,
                text=piece,
                token_count=count_tokens(piece),
                chunk_index=idx,
            )
        )
    return chunks


def chunk_documents(
    docs: list[Document],
    strategy: Literal["fixed", "heading"] = "fixed",
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    """Chunk a list of documents."""
    all_chunks: list[Chunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, strategy, chunk_size, chunk_overlap))
    return all_chunks
