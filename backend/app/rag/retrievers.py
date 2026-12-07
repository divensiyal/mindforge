"""Retrievers: BM25 (keyword), dense (embedding) and a hybrid of the two."""

import math
import re
import zlib
from collections import Counter
from typing import Protocol

import numpy as np

from app.rag.types import Chunk, Retriever

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self._chunks: list[Chunk] = []
        self._tf: list[Counter] = []
        self._df: Counter = Counter()
        self._avgdl = 0.0

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        self._tf = [Counter(tokenize(c.text)) for c in chunks]
        self._df = Counter(t for tf in self._tf for t in tf)
        total = sum(sum(tf.values()) for tf in self._tf)
        self._avgdl = total / len(chunks) if chunks else 0.0

    def _score(self, q_terms: list[str], i: int) -> float:
        tf, n = self._tf[i], len(self._chunks)
        dl = sum(tf.values())
        score = 0.0
        for t in q_terms:
            if t not in tf:
                continue
            idf = math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
            denom = tf[t] + self.k1 * (1 - self.b + self.b * dl / (self._avgdl or 1))
            score += idf * tf[t] * (self.k1 + 1) / denom
        return score

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        q = tokenize(query)
        scored = [(self._chunks[i], self._score(q, i)) for i in range(len(self._chunks))]
        scored = [s for s in scored if s[1] > 0]
        scored.sort(key=lambda s: s[1], reverse=True)
        return scored[:k]


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Offline embedder: hashed bag of words + bigrams, L2-normalised.

    Needs no model download, so it works in tests and on tiny deployments.
    Real semantic quality comes from SentenceTransformerEmbedder."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokenize(text)
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            for f in feats:
                out[row, zlib.crc32(f.encode()) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class SentenceTransformerEmbedder:
    """Real semantic embeddings. Optional dependency: pip install sentence-transformers"""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype=np.float32)


class DenseRetriever:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self._chunks: list[Chunk] = []
        self._matrix = np.zeros((0, 0), dtype=np.float32)

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        self._matrix = self.embedder.embed([c.text for c in chunks]) if chunks else np.zeros((0, 0))

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        if not self._chunks:
            return []
        sims = self._matrix @ self.embedder.embed([query])[0]
        top = np.argsort(-sims)[:k]
        return [(self._chunks[i], float(sims[i])) for i in top if sims[i] > 0]


class HybridRetriever:
    """Reciprocal rank fusion of several retrievers. Robust without score tuning."""

    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60):
        self.retrievers = retrievers
        self.rrf_k = rrf_k

    def index(self, chunks: list[Chunk]) -> None:
        for r in self.retrievers:
            r.index(chunks)

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for r in self.retrievers:
            for rank, (chunk, _) in enumerate(r.search(query, k * 3)):
                by_id[chunk.id] = chunk
                fused[chunk.id] = fused.get(chunk.id, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [(by_id[cid], score) for cid, score in ranked]
