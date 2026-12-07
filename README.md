# MindForge

**Should you use RAG, fine-tuning, or both? MindForge measures it and tells you.**

Upload your documents and describe the task. MindForge auto-generates an evaluation set, runs four setups against it (base model, RAG, LoRA fine-tuned, fine-tuned + RAG), scores them on accuracy, hallucination rate, latency and cost, recommends a winner with evidence, and deploys it as an API.

## Status

Early development. Building in phases:

1. Evaluation engine (synthetic Q&A generation + scoring)
2. RAG pipeline (chunking, embeddings, retrieval)
3. LoRA fine-tuning pipeline
4. Comparison dashboard + recommendation
5. One-click API deployment + live demo

## Stack

- Backend: Python, FastAPI
- Frontend: React
- Training: LoRA on small open models (Qwen2.5-1.5B / Llama-3.2-1B)

## Run the backend

```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Health check: http://localhost:8000/health
