"""Embedder selection. MINDFORGE_EMBEDDER picks the backend:

  hash                  offline hashed bag-of-words (no download; tests, tiny servers)
  fastembed             BAAI/bge-small-en-v1.5 on ONNX Runtime (real semantics, ~100 MB RAM, no torch)
  sentence-transformers same model on PyTorch (GPU machines)

If the chosen backend can't load, MindForge falls back to `hash` and says so in /health
instead of failing every request."""

import logging
import os
import threading
from collections import OrderedDict

import numpy as np

from app.rag.retrievers import Embedder, HashingEmbedder, SentenceTransformerEmbedder

log = logging.getLogger("mindforge.embeddings")
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class FastEmbedEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        from fastembed import TextEmbedding  # optional dependency

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name, cache_dir=os.getenv("FASTEMBED_CACHE_PATH"))

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = np.asarray(list(self._model.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.where(norms == 0, 1, norms)


class CachedEmbedder:
    """Memoises vectors by text. Dense and hybrid retrievers index the same chunks,
    and re-runs on the same documents are common, so this halves embedding work."""

    def __init__(self, inner: Embedder, max_items: int = 20_000):
        self.inner, self.max_items = inner, max_items
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def embed(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            vecs = self.inner.embed(missing)
            with self._lock:
                for t, v in zip(missing, vecs):
                    self._cache[t] = v
                    self._cache.move_to_end(t)
                while len(self._cache) > self.max_items:
                    self._cache.popitem(last=False)
        with self._lock:
            return np.stack([self._cache[t] for t in texts]) if texts else np.zeros((0, 0), np.float32)


_lock = threading.Lock()
_embedder: Embedder | None = None
_info: dict = {}


def _build(kind: str) -> tuple[Embedder, str]:
    model = os.getenv("MINDFORGE_EMBED_MODEL", DEFAULT_MODEL)
    if kind == "fastembed":
        return FastEmbedEmbedder(model), f"fastembed:{model}"
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(model), f"sentence-transformers:{model}"
    return HashingEmbedder(), "hash"


def get_embedder() -> Embedder:
    global _embedder, _info
    with _lock:
        if _embedder is None:
            kind = os.getenv("MINDFORGE_EMBEDDER", "hash").strip().lower()
            try:
                inner, name = _build(kind)
                _info = {"name": name, "requested": kind, "fallback": False}
            except Exception as e:  # missing package, model download blocked, out of memory...
                log.warning("embedder %r unavailable (%s); falling back to hash", kind, e)
                inner, name = HashingEmbedder(), "hash"
                _info = {"name": name, "requested": kind, "fallback": True, "error": str(e)[:200]}
            _embedder = CachedEmbedder(inner)
        return _embedder


def embedder_info() -> dict:
    get_embedder()
    return dict(_info)


def reset_embedder() -> None:
    """For tests: forget the cached choice so the env var is read again."""
    global _embedder, _info
    with _lock:
        _embedder, _info = None, {}


def warm_up(texts_by_size: dict[int, list[str]]) -> int:
    """Embed texts ahead of time (cached), so the first comparison on these documents
    doesn't pay for it. Returns how many texts were embedded."""
    emb = get_embedder()
    if embedder_info().get("name") == "hash":
        return 0  # instant anyway
    n = 0
    for texts in texts_by_size.values():
        if texts:
            emb.embed(texts)
            n += len(texts)
    return n
