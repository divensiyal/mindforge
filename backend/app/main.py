from fastapi import FastAPI

app = FastAPI(
    title="MindForge",
    description="Measure whether RAG, fine-tuning, or both is best for your data.",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "mindforge"}
