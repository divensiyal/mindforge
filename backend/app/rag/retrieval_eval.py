"""Judge the retriever on its own, separately from the LLM, so a bad RAG score
can be traced to retrieval or to generation."""

from pydantic import BaseModel

from app.eval.metrics import token_recall
from app.eval.schemas import EvalItem
from app.rag.types import Retriever


HIT_RECALL = 0.8  # a chunk "contains" the answer if it has >= 80% of the answer's words


class RetrievalReport(BaseModel):
    k: int
    n: int
    hit_rate: float  # share of questions where a retrieved chunk contains the reference answer
    mrr: float  # mean reciprocal rank of the first such chunk


def evaluate_retriever(retriever: Retriever, items: list[EvalItem], k: int = 4) -> RetrievalReport:
    items = [i for i in items if i.answerable]  # trap questions have no passage to find
    hits, rr_sum = 0, 0.0
    for item in items:
        for rank, (chunk, _) in enumerate(retriever.search(item.question, k), start=1):
            if item.reference_answer and token_recall(chunk.text, item.reference_answer) >= HIT_RECALL:
                hits += 1
                rr_sum += 1.0 / rank
                break
    n = len(items)
    return RetrievalReport(k=k, n=n, hit_rate=hits / n if n else 0.0, mrr=rr_sum / n if n else 0.0)
