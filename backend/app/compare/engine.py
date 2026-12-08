"""Run every candidate setup on the same questions and collect the evidence."""

import os
from pathlib import Path

from pydantic import BaseModel

from app.compare.reader import ExtractiveReader
from app.compare.recommend import Priorities, Recommendation, recommend
from app.core.llm import LLMClient, client_from_env
from app.eval.generator import generate_heuristic, generate_with_llm
from app.eval.runner import run_system
from app.eval.schemas import Document, EvalItem, EvalReport
from app.rag.chunker import chunk_documents
from app.rag.pipeline import BaseSystem, RAGSystem
from app.rag.retrieval_eval import RetrievalReport, evaluate_retriever
from app.rag.retrievers import BM25Retriever, DenseRetriever, HashingEmbedder, HybridRetriever

SETUPS = ["base", "rag-bm25", "rag-dense", "rag-hybrid"]


class ComparisonResult(BaseModel):
    mode: str  # "llm" or "demo"
    generation_method: str
    items: list[EvalItem]
    reports: list[EvalReport]
    retrieval: dict[str, RetrievalReport]
    recommendation: Recommendation


def _retriever(kind: str):
    if kind == "bm25":
        return BM25Retriever()
    if kind == "dense":
        return DenseRetriever(HashingEmbedder())
    return HybridRetriever([BM25Retriever(), DenseRetriever(HashingEmbedder())])


def _prices() -> tuple[float, float]:
    return (
        float(os.getenv("MINDFORGE_PRICE_PROMPT_PER_1K", "0")),
        float(os.getenv("MINDFORGE_PRICE_COMPLETION_PER_1K", "0")),
    )


def run_comparison(
    documents: list[Document],
    setups: list[str] | None = None,
    priorities: Priorities | None = None,
    per_passage: int = 4,
    max_items: int = 40,
    k: int = 3,
    chunk_size: int = 60,
    overlap: int = 15,
    llm: LLMClient | None = None,
) -> ComparisonResult:
    setups = setups or SETUPS
    unknown = set(setups) - set(SETUPS)
    if unknown:
        raise ValueError(f"unknown setups: {sorted(unknown)}")

    real_llm = llm or client_from_env()
    if real_llm:
        items, gen = generate_with_llm(documents, real_llm, per_passage), "llm"
        answerer, mode = real_llm, "llm"
        max_items = min(max_items, int(os.getenv("MINDFORGE_MAX_ITEMS_LIVE", "20")))
    else:
        items, gen = generate_heuristic(documents, per_passage), "heuristic"
        answerer, mode = ExtractiveReader(), "demo"
    items = items[:max_items]
    if not items:
        raise ValueError("could not generate any questions from these documents")

    chunks = chunk_documents(documents, chunk_size, overlap)
    p_in, p_out = _prices() if mode == "llm" else (0.0, 0.0)
    reports: list[EvalReport] = []
    retrieval: dict[str, RetrievalReport] = {}
    for name in setups:
        if name == "base":
            system = BaseSystem(answerer)
        else:
            r = _retriever(name.split("-", 1)[1])
            r.index(chunks)
            retrieval[name] = evaluate_retriever(r, items, k)
            system = RAGSystem(r, answerer, k)
        reports.append(run_system(name, system, items, p_in, p_out))

    return ComparisonResult(
        mode=mode, generation_method=gen, items=items, reports=reports,
        retrieval=retrieval, recommendation=recommend(reports, priorities),
    )


def samples_dir() -> Path:
    default = Path(__file__).resolve().parents[3] / "data" / "samples"
    return Path(os.getenv("MINDFORGE_SAMPLES_DIR", default))


def load_samples() -> list[Document]:
    folder = samples_dir()
    if not folder.is_dir():
        return []
    return [Document(id=p.stem, text=p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.md"))]
