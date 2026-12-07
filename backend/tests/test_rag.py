import re

import pytest
from fastapi.testclient import TestClient

from app.core.llm import LLMResponse
from app.eval.generator import generate_heuristic
from app.eval.runner import run_system
from app.eval.schemas import Document
from app.main import app
from app.rag.chunker import chunk_document, chunk_documents
from app.rag.pipeline import BaseSystem, RAGSystem
from app.rag.retrievers import BM25Retriever, DenseRetriever, HashingEmbedder, HybridRetriever
from app.rag.retrieval_eval import evaluate_retriever

DOCS = [
    Document(
        id="leave",
        text="Employees receive 24 days of paid leave each year. Unused leave can be carried "
        "over for up to 6 months. Sabbatical requests go to the Department Head.",
    ),
    Document(
        id="security",
        text="All laptops must use full disk encryption. Passwords must be rotated every 90 days "
        "and stored in the approved vault. Lost devices must be reported within 2 hours.",
    ),
    Document(
        id="travel",
        text="Domestic flights must be booked in economy class. Hotel stays are capped at 8000 "
        "rupees per night. Receipts must be submitted within 14 days of the trip.",
    ),
]


class ContextEchoLLM:
    """Pretends to be a model that answers correctly only when given the context:
    returns the context sentence that best overlaps the question."""

    def chat(self, system: str, user: str) -> LLMResponse:
        if "Context:" not in user:
            return LLMResponse(text="I have no idea")
        context, question = user.split("\n\nQuestion:")
        q = set(re.findall(r"\w+", question.lower()))
        sentences = re.split(r"(?<=[.!?])\s+", context.replace("Context:\n", ""))
        best = max(sentences, key=lambda s: len(q & set(re.findall(r"\w+", s.lower()))))
        return LLMResponse(text=best)


def test_chunker_overlap_and_coverage():
    doc = Document(id="d", text=" ".join(f"w{i}" for i in range(50)))
    chunks = chunk_document(doc, size=20, overlap=5)
    assert chunks[0].text.split()[-5:] == chunks[1].text.split()[:5]
    assert chunks[-1].text.endswith("w49")
    assert len({c.id for c in chunks}) == len(chunks)


def test_chunker_rejects_bad_params():
    with pytest.raises(ValueError):
        chunk_document(DOCS[0], size=10, overlap=10)


@pytest.mark.parametrize(
    "make",
    [
        lambda: BM25Retriever(),
        lambda: DenseRetriever(HashingEmbedder()),
        lambda: HybridRetriever([BM25Retriever(), DenseRetriever(HashingEmbedder())]),
    ],
)
def test_retrievers_find_the_right_document(make):
    r = make()
    r.index(chunk_documents(DOCS, size=40, overlap=5))
    assert r.search("how often must passwords be rotated", k=1)[0][0].doc_id == "security"
    assert r.search("hotel cap per night", k=1)[0][0].doc_id == "travel"


def test_empty_index_returns_nothing():
    for r in (BM25Retriever(), DenseRetriever(HashingEmbedder())):
        r.index([])
        assert r.search("anything") == []


def test_retrieval_eval_scores_hit_rate():
    items = generate_heuristic(DOCS)
    r = BM25Retriever()
    r.index(chunk_documents(DOCS, size=40, overlap=5))
    report = evaluate_retriever(r, items, k=3)
    assert report.n == len(items) > 0
    assert report.hit_rate > 0.8
    assert 0 < report.mrr <= 1


def test_rag_beats_base_model_through_the_runner():
    items = generate_heuristic(DOCS)
    r = BM25Retriever()
    r.index(chunk_documents(DOCS, size=40, overlap=5))
    llm = ContextEchoLLM()
    rag = run_system("rag", RAGSystem(r, llm, k=2), items)
    base = run_system("base", BaseSystem(llm), items)
    assert rag.groundedness > base.groundedness
    assert rag.f1 > base.f1
    assert base.hallucination_rate > rag.hallucination_rate


def test_rag_api_index_search_and_answer_without_llm(monkeypatch):
    monkeypatch.delenv("MINDFORGE_LLM_BASE_URL", raising=False)
    c = TestClient(app)
    docs = [d.model_dump() for d in DOCS]
    r = c.post("/rag/index", json={"collection": "t", "documents": docs, "chunk_size": 40, "overlap": 5})
    assert r.status_code == 200 and r.json()["chunks"] >= 3
    s = c.post("/rag/search", json={"collection": "t", "question": "passwords rotated", "k": 1})
    assert s.json()["results"][0]["doc_id"] == "security"
    assert c.post("/rag/answer", json={"collection": "t", "question": "x"}).status_code == 503
    assert c.post("/rag/search", json={"collection": "nope", "question": "x"}).status_code == 404
    bad = c.post("/rag/index", json={"collection": "t", "documents": docs, "chunk_size": 30, "overlap": 30})
    assert bad.status_code == 422
