# MindForge

[![CI](https://github.com/divensiyal/mindforge/actions/workflows/ci.yml/badge.svg)](https://github.com/divensiyal/mindforge/actions/workflows/ci.yml)

**Should you use RAG, fine-tuning, or both? MindForge measures it on your documents and tells you, with the statistics to back it.**

Teams usually guess between retrieval (RAG) and fine-tuning, then spend weeks and GPU money finding out. MindForge makes it a measurement:

1. **Writes a test set from your documents.** An LLM generates question/answer pairs from each passage; answers the passage doesn't support are dropped.
2. **Runs every setup on the same questions.** Base model, RAG with BM25 / dense / hybrid retrieval, and LoRA fine-tuned adapters (with or without RAG).
3. **Scores them.** Token F1, exact match, hallucination rate (groundedness check), refusal rate, retrieval hit rate and MRR, latency (avg, p95) and cost.
4. **Recommends one.** Metrics are weighted by your priorities, and a paired bootstrap test says whether the winner's lead is real or within noise.

## Status

| Phase | What | State |
|---|---|---|
| 1 | Evaluation engine (synthetic Q&A, metrics, runner) | Done |
| 2 | RAG pipeline (chunking, BM25 / dense / hybrid, retrieval eval) | Done |
| 3 | LoRA fine-tuning (leak-free split, training script, adapter setup) | Done, GPU run pending |
| 4 | Comparison engine, recommendation, React dashboard | Done |
| 5 | Deployment (Docker, Render + Vercel, CI, rate limits, retries) | Config done, see [docs/DEPLOY.md](docs/DEPLOY.md) |

## Run it locally

Backend (Python 3.11+):

```bash
cd backend
pip install -r requirements-dev.txt
uvicorn app.main:app --reload        # http://localhost:8000/docs
pytest -q
```

Frontend (Node 18+):

```bash
cd frontend
npm install
npm run dev                          # http://localhost:5173
```

Click **Load sample handbook**, then **Run comparison**.

### Demo mode vs live LLM

With no LLM configured, MindForge runs in **demo mode**: questions are fill-in-the-blank and answers come from an offline extractive reader. The whole pipeline runs, but the scores don't represent a real model. For real results, point it at any OpenAI-compatible endpoint (Groq, OpenRouter, Together, Ollama, vLLM):

```bash
export MINDFORGE_LLM_BASE_URL=https://api.groq.com/openai/v1
export MINDFORGE_LLM_API_KEY=...
export MINDFORGE_LLM_MODEL=...
# optional, for cost numbers
export MINDFORGE_PRICE_PROMPT_PER_1K=0.0005
export MINDFORGE_PRICE_COMPLETION_PER_1K=0.0008
```

Fine-tuning runs on a free GPU: see [docs/TRAINING.md](docs/TRAINING.md).

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status and whether an LLM is configured |
| `GET /samples` | The sample handbook |
| `POST /eval/generate` | Documents to a test set |
| `POST /eval/score` | Score any setup's outputs |
| `POST /rag/index`, `/rag/search`, `/rag/answer` | RAG collections |
| `POST /compare/run` | Full comparison and recommendation |
| `POST /compare/recommend` | Re-rank reports, e.g. adding a fine-tuned adapter scored on Colab |

## Design decisions

- **Vendor-neutral.** One OpenAI-compatible client, so any provider or a local model works.
- **Fair comparison.** Every setup is scored against the same source passage, and training questions never overlap test questions.
- **Refusals aren't hallucinations.** "I don't know" is tracked as a refusal, not counted as made-up content.
- **Noise isn't a winner.** Latency gaps under 5 ms and cost gaps under $0.0001 count as ties, and quality gaps are bootstrap-tested.

## Stack

FastAPI · Pydantic · NumPy · React + Vite · PEFT/Transformers (training) · pytest · Docker · GitHub Actions · Render · Vercel
