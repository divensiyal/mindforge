import os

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

app = FastAPI(
    title="MindForge",
    description="Measure whether RAG, fine-tuning, or both is best for your data.",
    version="0.6.1",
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
