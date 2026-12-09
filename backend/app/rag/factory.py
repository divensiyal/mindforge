from app.rag.embeddings import get_embedder
from app.rag.retrievers import BM25Retriever, DenseRetriever, HybridRetriever
from app.rag.types import Retriever

RETRIEVER_KINDS = ("bm25", "dense", "hybrid")


def make_retriever(kind: str) -> Retriever:
    if kind == "bm25":
        return BM25Retriever()
    if kind == "dense":
        return DenseRetriever(get_embedder())
    if kind == "hybrid":
        return HybridRetriever([BM25Retriever(), DenseRetriever(get_embedder())])
    raise ValueError(f"unknown retriever kind: {kind}")
