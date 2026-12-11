"""Run every candidate setup on the same questions and collect the evidence."""

import math
import os
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field

from app.compare.reader import ExtractiveReader
from app.compare.recommend import Priorities, Recommendation, recommend
from app.core.llm import CachingLLM, LLMClient, client_from_env
from app.eval.generator import count_passages, generate_heuristic, generate_with_llm
from app.eval.judge import judge_reports
from app.eval.runner import run_system
from app.eval.schemas import Document, EvalItem, EvalReport
from app.rag.chunker import chunk_documents
from app.rag.embeddings import embedder_info
from app.rag.factory import make_retriever
from app.rag.pipeline import BaseSystem, RAGSystem
from app.rag.retrieval_eval import RetrievalReport, evaluate_retriever

SETUPS = ["base", "rag-bm25", "rag-dense", "rag-hybrid"]

# on_progress(stage, done, total, step, steps)
ProgressFn = Callable[[str, int, int, int, int], None]


class ComparisonResult(BaseModel):
    mode: str  # "llm", "demo" or "benchmark"
    generation_method: str
    judged: bool = False
    embedder: str = "hash"
    items: list[EvalItem]
    reports: list[EvalReport]
    retrieval: dict[str, RetrievalReport]
    recommendation: Recommendation
    meta: dict = Field(default_factory=dict)


# List prices (USD per 1K tokens) used when no MINDFORGE_PRICE_* is set, so the cost
# column shows what a run would cost on a paid plan. Source: console.groq.com/docs/models, Dec 2026.
KNOWN_PRICES = {
    "openai/gpt-oss-20b": (0.00017, 0.00036),
    "openai/gpt-oss-120b": (0.00033, 0.00071),
}


def _prices(model: str | None = None) -> tuple[float, float]:
    default_in, default_out = KNOWN_PRICES.get(model or "", (0.0, 0.0))
    return (
        float(os.getenv("MINDFORGE_PRICE_PROMPT_PER_1K", default_in)),
        float(os.getenv("MINDFORGE_PRICE_COMPLETION_PER_1K", default_out)),
    )


def _concurrency() -> int:
    return max(1, int(os.getenv("MINDFORGE_LLM_CONCURRENCY", "4")))


class _Tracker:
    """Thread-safe-enough counter for progress reporting (GIL makes += on ints atomic enough here)."""

    def __init__(self, fn: ProgressFn | None, steps: int):
        self.fn, self.steps, self.step = fn, steps, 0
        self.stage, self.done, self.total = "", 0, 0

    def start(self, stage: str, total: int) -> None:
        self.step += 1
        self.stage, self.done, self.total = stage, 0, total
        self._emit()

    def tick(self) -> None:
        self.done += 1
        self._emit()

    def _emit(self) -> None:
        if self.fn:
            self.fn(self.stage, self.done, self.total, self.step, self.steps)


def spread_across_documents(items: list[EvalItem], n: int) -> list[EvalItem]:
    """Pick n items round-robin across documents, so a small test set still covers
    every document instead of only the first one or two."""
    by_doc: dict[str, list[EvalItem]] = {}
    for it in items:
        by_doc.setdefault(it.doc_id, []).append(it)
    queues = list(by_doc.values())
    picked: list[EvalItem] = []
    while len(picked) < n and any(queues):
        for q in queues:
            if q and len(picked) < n:
                picked.append(q.pop(0))
    return picked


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
    judge: bool = True,
    on_progress: ProgressFn | None = None,
) -> ComparisonResult:
    setups = setups or SETUPS
    unknown = set(setups) - set(SETUPS)
    if unknown:
        raise ValueError(f"unknown setups: {sorted(unknown)}")

    real_llm = llm or client_from_env()
    use_judge = bool(real_llm) and judge
    track = _Tracker(on_progress, steps=1 + len(setups) + int(use_judge))
    conc = _concurrency() if real_llm else 1

    n_passages = count_passages(documents)
    track.start("Writing test questions", n_passages if real_llm else 1)
    if real_llm:
        # Free-tier limits make every LLM call count: 12 questions keeps a full
        # 4-setup run to a few minutes. Raise MINDFORGE_LIVE_QUESTIONS on a paid key.
        max_items = min(max_items, int(os.getenv("MINDFORGE_LIVE_QUESTIONS", "12")))
        # Ask for only as many questions per passage as the run will use (+50% for filtering).
        per_passage = max(1, min(per_passage, math.ceil(1.5 * max_items / max(n_passages, 1))))
        items, gen = generate_with_llm(documents, real_llm, per_passage, conc, track.tick), "llm"
        answerer, mode = CachingLLM(real_llm), "llm"
    else:
        items, gen = generate_heuristic(documents, per_passage), "heuristic"
        answerer, mode = ExtractiveReader(), "demo"
        track.tick()
    items = spread_across_documents(items, max_items)
    if not items:
        raise ValueError("could not generate any questions from these documents")

    chunks = chunk_documents(documents, chunk_size, overlap)
    p_in, p_out = _prices(getattr(real_llm, "model", None)) if mode == "llm" else (0.0, 0.0)
    reports: list[EvalReport] = []
    retrieval: dict[str, RetrievalReport] = {}
    for name in setups:
        track.start(f"Running {name}", len(items))
        if name == "base":
            system = BaseSystem(answerer)
        else:
            r = make_retriever(name.split("-", 1)[1])
            r.index(chunks)
            retrieval[name] = evaluate_retriever(r, items, k)
            system = RAGSystem(r, answerer, k)
        reports.append(run_system(name, system, items, p_in, p_out, conc, track.tick))

    if use_judge:
        track.start("Grading answers", len(items))
        reports = judge_reports(real_llm, items, reports, conc, track.tick)

    return ComparisonResult(
        mode=mode, generation_method=gen, judged=use_judge, embedder=embedder_info()["name"],
        items=items, reports=reports, retrieval=retrieval,
        recommendation=recommend(reports, priorities),
    )


def _data_dir(name: str, env: str) -> Path:
    default = Path(__file__).resolve().parents[3] / "data" / name
    return Path(os.getenv(env, default))


def samples_dir() -> Path:
    return _data_dir("samples", "MINDFORGE_SAMPLES_DIR")


def benchmarks_dir() -> Path:
    return _data_dir("benchmarks", "MINDFORGE_BENCHMARKS_DIR")


def load_samples() -> list[Document]:
    folder = samples_dir()
    if not folder.is_dir():
        return []
    return [Document(id=p.stem, text=p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.md"))]


def load_benchmarks() -> list[tuple[str, ComparisonResult]]:
    """Pre-computed results (e.g. fine-tuned runs from Colab) shipped with the app."""
    folder = benchmarks_dir()
    if not folder.is_dir():
        return []
    out = []
    for p in sorted(folder.glob("*.json")):
        try:
            out.append((p.stem, ComparisonResult.model_validate_json(p.read_text(encoding="utf-8"))))
        except ValueError:
            continue  # skip malformed files rather than break the endpoint
    return out
