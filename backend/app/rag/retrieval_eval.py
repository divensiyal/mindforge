"""Judge the retriever on its own, separately from the LLM, so a bad RAG score
can be traced to retrieval or to generation."""

from pydantic import BaseModel

from app.eval.metrics import normalize
from app.eval.schemas import EvalItem
from app.rag.types import Retriever


class RetrievalReport(BaseModel):
    k: int
    n: int
    hit_rate: float  # share of questions where a retrieved chunk contains the reference answer
    mrr: float  # mean reciprocal rank of the first such chunk


def evaluate_retriever(retriever: Retriever, items: list[EvalItem], k: int = 4) -> RetrievalReport:
    hits, rr_sum = 0, 0.0
    for item in items:
        answer = normalize(item.reference_answer)
        for rank, (chunk, _) in enumerate(retriever.search(item.question, k), start=1):
            if answer and answer in normalize(chunk.text):
                hits += 1
                rr_sum += 1.0 / rank
                break
    n = len(items)
    return RetrievalReport(k=k, n=n, hit_rate=hits / n if n else 0.0, mrr=rr_sum / n if n else 0.0)
