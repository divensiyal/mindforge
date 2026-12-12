"""Retrieval auto-tuner: pick chunk size and top-k per retriever, with zero LLM calls.

Tuned on a DEV set of questions that is disjoint from the test set (surplus questions
the generator wrote anyway), so the reported test scores are not inflated by tuning.

Bigger chunks and larger k almost always find more answers, so "best hit rate" would
just pick the biggest context. Instead: take the best hit rate, then choose the
CHEAPEST config (fewest context words sent to the LLM) within `tolerance` of it."""

from pydantic import BaseModel

from app.eval.schemas import Document, EvalItem
from app.rag.chunker import chunk_documents
from app.rag.factory import make_retriever
from app.rag.retrieval_eval import evaluate_retriever

DEFAULT_SIZES = (40, 80, 120, 200)
DEFAULT_KS = (2, 3, 5)
MAX_TUNING_WORDS = 15_000  # bigger corpora: skip on the free demo server (embedding cost)
MIN_DEV_QUESTIONS = 4


class TuningPoint(BaseModel):
    chunk_size: int
    k: int
    hit_rate: float
    mrr: float
    context_words: int


class RetrieverTuning(BaseModel):
    kind: str
    best: TuningPoint
    grid: list[TuningPoint]


class TuningReport(BaseModel):
    dev_questions: int
    tolerance: float
    skipped_reason: str | None = None
    default_chunk_size: int
    default_k: int
    retrievers: dict[str, RetrieverTuning] = {}

    def config_for(self, kind: str) -> tuple[int, int]:
        t = self.retrievers.get(kind)
        return (t.best.chunk_size, t.best.k) if t else (self.default_chunk_size, self.default_k)


def pick_best(grid: list[TuningPoint], tolerance: float) -> TuningPoint:
    top = max(p.hit_rate for p in grid)
    close = [p for p in grid if p.hit_rate >= top - tolerance - 1e-9]
    return min(close, key=lambda p: (p.context_words, -p.mrr, -p.hit_rate))


def grid_size(kinds: list[str], sizes=DEFAULT_SIZES, ks=DEFAULT_KS) -> int:
    return len(kinds) * len(sizes) * len(ks)


def tune(
    documents: list[Document],
    kinds: list[str],
    dev_items: list[EvalItem],
    default_chunk_size: int = 60,
    default_k: int = 3,
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    ks: tuple[int, ...] = DEFAULT_KS,
    tolerance: float = 0.05,
    on_point=None,
) -> TuningReport:
    dev = [i for i in dev_items if i.answerable]
    report = TuningReport(dev_questions=len(dev), tolerance=tolerance,
                          default_chunk_size=default_chunk_size, default_k=default_k)
    words = sum(len(d.text.split()) for d in documents)
    if len(dev) < MIN_DEV_QUESTIONS:
        report.skipped_reason = f"only {len(dev)} held-out questions (need {MIN_DEV_QUESTIONS}); using defaults"
        return report
    if words > MAX_TUNING_WORDS:
        report.skipped_reason = f"{words:,} words is too large to tune on the demo server; using defaults"
        return report

    max_k = max(ks)
    for kind in kinds:
        grid: list[TuningPoint] = []
        for size in sizes:
            retriever = make_retriever(kind)
            retriever.index(chunk_documents(documents, size, size // 4))
            for k in ks:
                rr = evaluate_retriever(retriever, dev, min(k, max_k))
                grid.append(TuningPoint(chunk_size=size, k=k, hit_rate=rr.hit_rate, mrr=rr.mrr,
                                        context_words=size * k))
                if on_point:
                    on_point()
        report.retrievers[kind] = RetrieverTuning(kind=kind, best=pick_best(grid, tolerance), grid=grid)
    return report
