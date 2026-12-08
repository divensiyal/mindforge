from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.core.llm import client_from_env
from app.core.ratelimit import rate_limited
from app.eval.schemas import Document, SystemOutput
from app.rag.chunker import chunk_documents
from app.rag.pipeline import RAGSystem
from app.rag.retrievers import BM25Retriever, DenseRetriever, HashingEmbedder, HybridRetriever
from app.rag.types import Retriever

router = APIRouter(prefix="/rag", tags=["rag"])

# In-memory collections. Phase 5 moves this to persistent storage.
_COLLECTIONS: dict[str, Retriever] = {}


def build_retriever(kind: str) -> Retriever:
    if kind == "bm25":
        return BM25Retriever()
    if kind == "dense":
        return DenseRetriever(HashingEmbedder())
    return HybridRetriever([BM25Retriever(), DenseRetriever(HashingEmbedder())])


class IndexRequest(BaseModel):
    collection: str = Field(min_length=1)
    documents: list[Document] = Field(min_length=1)
    retriever: Literal["bm25", "dense", "hybrid"] = "hybrid"
    chunk_size: int = Field(default=120, ge=20, le=1000)
    overlap: int = Field(default=20, ge=0)


@router.post("/index")
def index(req: IndexRequest) -> dict:
    if req.overlap >= req.chunk_size:
        raise HTTPException(422, "overlap must be smaller than chunk_size")
    chunks = chunk_documents(req.documents, req.chunk_size, req.overlap)
    retriever = build_retriever(req.retriever)
    retriever.index(chunks)
    _COLLECTIONS[req.collection] = retriever
    return {"collection": req.collection, "chunks": len(chunks), "retriever": req.retriever}


class QueryRequest(BaseModel):
    collection: str
    question: str = Field(min_length=1)
    k: int = Field(default=4, ge=1, le=20)


def _get(collection: str) -> Retriever:
    if collection not in _COLLECTIONS:
        raise HTTPException(404, f"Unknown collection '{collection}'. Index it first.")
    return _COLLECTIONS[collection]


@router.post("/search")
def search(req: QueryRequest) -> dict:
    hits = _get(req.collection).search(req.question, req.k)
    return {"results": [{"chunk_id": c.id, "doc_id": c.doc_id, "text": c.text, "score": s} for c, s in hits]}


@router.post("/answer", response_model=SystemOutput, dependencies=[Depends(rate_limited)])
def answer(req: QueryRequest) -> SystemOutput:
    llm = client_from_env()
    if llm is None:
        raise HTTPException(503, "No LLM configured. Set MINDFORGE_LLM_BASE_URL, _API_KEY and _MODEL.")
    return RAGSystem(_get(req.collection), llm, req.k)(req.question)
