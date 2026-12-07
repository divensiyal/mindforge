from fastapi import FastAPI

from app.api import eval as eval_api
from app.api import rag as rag_api

app = FastAPI(
    title="MindForge",
    description="Measure whether RAG, fine-tuning, or both is best for your data.",
    version="0.1.0",
)


app.include_router(eval_api.router)
app.include_router(rag_api.router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "mindforge"}
