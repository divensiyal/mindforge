"""One-click deploy: turn the winning setup into a live question-answering endpoint.

MindForge measures, recommends, then ships: POST /deployments with the documents and the
chosen setup (and the chunk size / k the tuner picked) returns an endpoint that answers
questions with cited sources. Deployments live in memory on the free demo server, so they
expire after a TTL or a restart; a production version would persist the index (e.g. pgvector)."""

import os
import secrets
import threading
import time
from collections import OrderedDict

from pydantic import BaseModel

from app.compare.reader import ExtractiveReader
from app.core.llm import client_from_env
from app.eval.metrics import is_abstention
from app.eval.schemas import Document
from app.rag.chunker import chunk_documents
from app.rag.factory import RETRIEVER_KINDS, make_retriever
from app.rag.pipeline import BASE_SYSTEM, RAG_SYSTEM
from app.rag.types import Retriever

DEPLOYABLE = ["base"] + [f"rag-{k}" for k in RETRIEVER_KINDS]


class Deployment(BaseModel):
    id: str
    title: str
    setup: str
    chunk_size: int
    k: int
    n_documents: int
    n_chunks: int
    created_at: float
    expires_at: float
    mode: str  # "llm" or "demo"


class Source(BaseModel):
    doc_id: str
    chunk_id: str
    text: str
    score: float


class Answer(BaseModel):
    answer: str
    refused: bool
    sources: list[Source]
    latency_s: float
    setup: str


class DeploymentStore:
    def __init__(self, max_items: int = 25, ttl_s: float = 24 * 3600, clock=time.time):
        self.max_items, self.ttl_s, self._clock = max_items, ttl_s, clock
        self._items: OrderedDict[str, tuple[Deployment, Retriever | None]] = OrderedDict()
        self._lock = threading.Lock()

    def _evict(self) -> None:
        now = self._clock()
        for key in [k for k, (d, _) in self._items.items() if d.expires_at <= now]:
            del self._items[key]
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)

    def create(self, documents: list[Document], setup: str, chunk_size: int, k: int, title: str = "") -> Deployment:
        if setup not in DEPLOYABLE:
            raise ValueError(f"'{setup}' can't be deployed on this server (deployable: {', '.join(DEPLOYABLE)})")
        retriever = None
        n_chunks = 0
        if setup != "base":
            chunks = chunk_documents(documents, chunk_size, chunk_size // 4)
            retriever = make_retriever(setup.split("-", 1)[1])
            retriever.index(chunks)
            n_chunks = len(chunks)
        now = self._clock()
        dep = Deployment(
            id=secrets.token_urlsafe(9), title=title or f"MindForge {setup}", setup=setup,
            chunk_size=chunk_size, k=k, n_documents=len(documents), n_chunks=n_chunks,
            created_at=now, expires_at=now + self.ttl_s, mode="llm" if client_from_env() else "demo",
        )
        with self._lock:
            self._items[dep.id] = (dep, retriever)
            self._evict()
        return dep

    def get(self, dep_id: str) -> tuple[Deployment, Retriever | None] | None:
        with self._lock:
            self._evict()
            return self._items.get(dep_id)

    def ask(self, dep_id: str, question: str) -> Answer:
        found = self.get(dep_id)
        if found is None:
            raise KeyError(dep_id)
        dep, retriever = found
        llm = client_from_env() or ExtractiveReader()
        start = time.perf_counter()
        sources: list[Source] = []
        if retriever is None:
            resp = llm.chat(BASE_SYSTEM, question)
        else:
            hits = retriever.search(question, dep.k)
            sources = [Source(doc_id=c.doc_id, chunk_id=c.id, text=c.text, score=round(float(s), 4)) for c, s in hits]
            user = "Context:\n" + "\n---\n".join(s.text for s in sources) + f"\n\nQuestion: {question}"
            resp = llm.chat(RAG_SYSTEM, user)
        answer = resp.text.strip()
        refused = is_abstention(answer)
        return Answer(
            answer=answer, refused=refused, sources=[] if refused else sources,
            latency_s=round(time.perf_counter() - start, 3), setup=dep.setup,
        )


store = DeploymentStore(ttl_s=float(os.getenv("MINDFORGE_DEPLOY_TTL_HOURS", "24")) * 3600)
