import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import compare as compare_api
from app.api import eval as eval_api
from app.api import rag as rag_api
from app.core.llm import client_from_env

app = FastAPI(
    title="MindForge",
    description="Measure whether RAG, fine-tuning, or both is best for your data.",
    version="0.4.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("MINDFORGE_CORS_ORIGINS", "*").split(",")],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(eval_api.router)
app.include_router(rag_api.router)
app.include_router(compare_api.router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "mindforge", "llm_configured": client_from_env() is not None}
