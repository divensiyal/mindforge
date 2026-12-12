"""Candidate setups the evaluation runner can score. Each is a callable
question -> SystemOutput, so base model, RAG, fine-tuned and hybrid all look the same to the runner."""

import time

from app.core.llm import LLMClient
from app.eval.schemas import SystemOutput
from app.rag.types import Retriever

RAG_SYSTEM = (
    "Answer the question using ONLY the context. Reply with a short answer (a phrase or one "
    "sentence). If the context does not contain the answer, reply exactly: I don't know."
)
BASE_SYSTEM = (
    "Answer the question with a short answer (a phrase or one sentence). "
    "If you do not know the answer, reply exactly: I don't know."
)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _latency(start: float, resp) -> float:
    """Provider-reported time when available, so waiting in the rate limiter or
    reusing a cached answer doesn't distort the speed comparison."""
    return resp.latency_s if getattr(resp, "latency_s", 0) else time.perf_counter() - start


class BaseSystem:
    """Plain model, no documents. The baseline every other setup must beat."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def __call__(self, question: str) -> SystemOutput:
        start = time.perf_counter()
        resp = self.llm.chat(BASE_SYSTEM, question)
        return SystemOutput(
            answer=resp.text.strip(),
            contexts=[],
            latency_s=_latency(start, resp),
            prompt_tokens=resp.prompt_tokens or _estimate_tokens(BASE_SYSTEM + question),
            completion_tokens=resp.completion_tokens or _estimate_tokens(resp.text),
        )


class RAGSystem:
    def __init__(self, retriever: Retriever, llm: LLMClient, k: int = 4):
        self.retriever, self.llm, self.k = retriever, llm, k

    def __call__(self, question: str) -> SystemOutput:
        start = time.perf_counter()
        hits = self.retriever.search(question, self.k)
        contexts = [c.text for c, _ in hits]
        retrieval_s = time.perf_counter() - start
        user = "Context:\n" + "\n---\n".join(contexts) + f"\n\nQuestion: {question}"
        resp = self.llm.chat(RAG_SYSTEM, user)
        return SystemOutput(
            answer=resp.text.strip(),
            contexts=contexts,
            latency_s=retrieval_s + resp.latency_s if resp.latency_s else time.perf_counter() - start,
            prompt_tokens=resp.prompt_tokens or _estimate_tokens(RAG_SYSTEM + user),
            completion_tokens=resp.completion_tokens or _estimate_tokens(resp.text),
        )
