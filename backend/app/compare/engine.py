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
from app.eval.unanswerable import generate_unanswerable_heuristic, generate_unanswerable_llm
from app.finetune.dataset import drop_leaks
from app.rag.tuner import TuningReport, grid_size, tune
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
    tuning: TuningReport | None = None
    setup_config: dict[str, dict] = Field(default_factory=dict)  # chunk_size / k used per RAG setup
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


TRAP_FRACTION = 0.25  # trap questions per answerable test question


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
    tune_retrieval: bool = True,
    unanswerable: bool = True,
    on_progress: ProgressFn | None = None,
) -> ComparisonResult:
    setups = setups or SETUPS
    unknown = set(setups) - set(SETUPS)
    if unknown:
        raise ValueError(f"unknown setups: {sorted(unknown)}")

    real_llm = llm or client_from_env()
    use_judge = bool(real_llm) and judge
    rag_kinds = list(dict.fromkeys(s.split("-", 1)[1] for s in setups if s.startswith("rag-")))
    do_tune = tune_retrieval and bool(rag_kinds)
    track = _Tracker(on_progress, steps=1 + int(unanswerable) + int(do_tune) + len(setups) + int(use_judge))
    conc = _concurrency() if real_llm else 1

    # 1. Answerable questions. Generate extra: the surplus becomes the tuning (dev) set.
    n_passages = count_passages(documents)
    track.start("Writing test questions", n_passages if real_llm else 1)
    if real_llm:
        # Free-tier limits make every LLM call count: 12 questions keeps a full
        # 4-setup run to a few minutes. Raise MINDFORGE_LIVE_QUESTIONS on a paid key.
        max_items = min(max_items, int(os.getenv("MINDFORGE_LIVE_QUESTIONS", "12")))
        want = (2.0 if do_tune else 1.5) * max_items
        per_passage = max(1, min(per_passage, math.ceil(want / max(n_passages, 1))))
        items, gen = generate_with_llm(documents, real_llm, per_passage, conc, track.tick), "llm"
        answerer, mode = CachingLLM(real_llm), "llm"
    else:
        items, gen = generate_heuristic(documents, per_passage), "heuristic"
        answerer, mode = ExtractiveReader(), "demo"
        track.tick()
    n_test = min(max_items, math.ceil(0.6 * len(items))) if do_tune else max_items
    test = spread_across_documents(items, n_test)
    if not test:
        raise ValueError("could not generate any questions from these documents")
    test_ids = {i.id for i in test}
    dev = drop_leaks([i for i in items if i.id not in test_ids], test)  # never tune on test questions

    # 2. Trap questions the documents can't answer.
    traps: list[EvalItem] = []
    if unanswerable:
        n_traps = max(2, round(len(test) * TRAP_FRACTION))
        track.start("Writing trap questions", 1)
        if real_llm:
            traps = generate_unanswerable_llm(documents, real_llm, n_traps, avoid=[i.question for i in items])
        else:
            traps = generate_unanswerable_heuristic(dev + test, n_traps)
        track.tick()
    eval_items = test + traps

    # 3. Tune chunk size and k per retriever on the dev set (no LLM calls).
    tuning = None
    if do_tune:
        track.start("Tuning retrieval", grid_size(rag_kinds))
        tuning = tune(documents, rag_kinds, dev, chunk_size, k, on_point=track.tick)
        if tuning.skipped_reason:
            track.done = track.total
            track._emit()

    # 4. Run every setup on the same questions.
    p_in, p_out = _prices(getattr(real_llm, "model", None)) if mode == "llm" else (0.0, 0.0)
    chunk_cache: dict[int, list] = {}
    reports: list[EvalReport] = []
    retrieval: dict[str, RetrievalReport] = {}
    setup_config: dict[str, dict] = {}
    for name in setups:
        track.start(f"Running {name}", len(eval_items))
        if name == "base":
            system = BaseSystem(answerer)
        else:
            kind = name.split("-", 1)[1]
            cs, kk = tuning.config_for(kind) if tuning else (chunk_size, k)
            ov = overlap if cs == chunk_size else cs // 4
            if cs not in chunk_cache:
                chunk_cache[cs] = chunk_documents(documents, cs, ov)
            r = make_retriever(kind)
            r.index(chunk_cache[cs])
            retrieval[name] = evaluate_retriever(r, eval_items, kk)
            setup_config[name] = {"chunk_size": cs, "k": kk, "tuned": bool(tuning and kind in tuning.retrievers)}
            system = RAGSystem(r, answerer, kk)
        reports.append(run_system(name, system, eval_items, p_in, p_out, conc, track.tick))

    # 5. Grade with the LLM judge (answerable questions only; traps are graded by refusal).
    if use_judge:
        track.start("Grading answers", len(test))
        reports = judge_reports(real_llm, eval_items, reports, conc, track.tick)

    return ComparisonResult(
        mode=mode, generation_method=gen, judged=use_judge, embedder=embedder_info()["name"],
        items=eval_items, reports=reports, retrieval=retrieval,
        recommendation=recommend(reports, priorities), tuning=tuning, setup_config=setup_config,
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
