import logging
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import compare as compare_api
from app.api import deployments as deployments_api
from app.api import documents as documents_api
from app.api import eval as eval_api
from app.api import rag as rag_api
from app.core.llm import LLMError, client_from_env
from app.rag.embeddings import embedder_info

def _warm_sample_embeddings() -> None:
    """Pre-embed the sample handbook at every chunk size the tuner tries, in the background.
    On a free-tier CPU this turns the demo's first run from minutes of embedding into cache hits."""
    try:
        from app.compare.engine import load_samples
        from app.rag.chunker import chunk_documents
        from app.rag.embeddings import warm_up
        from app.rag.tuner import DEFAULT_SIZES

        docs = load_samples()
        sizes = sorted({*DEFAULT_SIZES, 60})
        n = warm_up({size: [c.text for c in chunk_documents(docs, size, size // 4)] for size in sizes})
        logging.getLogger("mindforge").info("warmed %d sample chunk embeddings", n)
    except Exception as e:  # warming is an optimisation; never take the server down for it
        logging.getLogger("mindforge").warning("embedding warm-up skipped: %s", e)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if os.getenv("MINDFORGE_WARMUP", "1") != "0":
        threading.Thread(target=_warm_sample_embeddings, daemon=True, name="mindforge-warmup").start()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="MindForge",
    description="Measure whether RAG, fine-tuning, or both is best for your data.",
    version="0.7.1",
)

app.add_middleware(
    CORSMiddleware,
    # Browsers send the origin without a trailing slash, so normalise what was configured.
    allow_origins=[o.strip().rstrip("/") for o in os.getenv("MINDFORGE_CORS_ORIGINS", "*").split(",") if o.strip()],
    # e.g. https://mindforge[a-z0-9-]*\.vercel\.app to also allow Vercel preview deployments
    allow_origin_regex=os.getenv("MINDFORGE_CORS_ORIGIN_REGEX") or None,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(LLMError)
async def llm_error(_: Request, exc: LLMError) -> JSONResponse:
    return JSONResponse(status_code=502, content={"detail": f"The LLM provider failed: {exc}"})


app.include_router(eval_api.router)
app.include_router(rag_api.router)
app.include_router(compare_api.router)
app.include_router(documents_api.router)
app.include_router(deployments_api.router)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "mindforge",
        "version": app.version,
        "llm_configured": client_from_env() is not None,
        "embedder": embedder_info(),
    }
