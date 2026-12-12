"""Sentence-aware chunking.

A plain sliding word window cuts sentences in half, so the fact a question needs can end
up split across two chunks and neither one answers it. Here chunks are packed from whole
sentences (up to `size` words), and the overlap carries whole trailing sentences into the
next chunk. Only a single sentence longer than `size` falls back to a word window."""

import re

from app.eval.schemas import Document
from app.rag.types import Chunk

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_PARAGRAPH = re.compile(r"\n\s*\n")


def _windows(words: list[str], size: int, overlap: int) -> list[list[str]]:
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(words[start : start + size])
        if start + size >= len(words):
            break
    return out


def _sentences(text: str) -> list[list[str]]:
    out = []
    for para in _PARAGRAPH.split(text):
        for sent in _SENTENCE.split(para.strip()):
            words = sent.split()
            if words:
                out.append(words)
    return out


def chunk_document(doc: Document, size: int = 120, overlap: int = 20) -> list[Chunk]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    pieces: list[list[str]] = []
    current: list[list[str]] = []  # sentences in the chunk being built

    def flush() -> None:
        if current:
            pieces.append([w for s in current for w in s])

    for sent in _sentences(doc.text):
        if len(sent) > size:  # one huge sentence: emit it as overlapping word windows
            flush()
            pieces.extend(_windows(sent, size, overlap))
            current = []
            continue
        if current and sum(map(len, current)) + len(sent) > size:
            flush()
            carry: list[list[str]] = []
            for prev in reversed(current):  # carry whole trailing sentences as overlap
                if sum(map(len, carry)) + len(prev) > overlap:
                    break
                carry.insert(0, prev)
            current = carry if sum(map(len, carry)) + len(sent) <= size else []
        current.append(sent)
    flush()
    return [Chunk(id=f"{doc.id}:{i}", doc_id=doc.id, text=" ".join(words)) for i, words in enumerate(pieces)]


def chunk_documents(docs: list[Document], size: int = 120, overlap: int = 20) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, size, overlap)]
