# MindForge

[![CI](https://github.com/divensiyal/mindforge/actions/workflows/ci.yml/badge.svg)](https://github.com/divensiyal/mindforge/actions/workflows/ci.yml)

**Should you use RAG, fine-tuning, or both? MindForge measures it on your documents and tells you, with the statistics to back it.**

Teams usually guess between retrieval (RAG) and fine-tuning, then spend weeks and GPU money finding out. MindForge makes it a measurement:

1. **Writes a test set from your documents** (PDF, TXT, Markdown). An LLM writes question/answer pairs per passage; answers the passage doesn't support are dropped.
2. **Runs every setup on the same questions:** base model, RAG with BM25 / dense (bge-small) / hybrid retrieval, and LoRA fine-tuned adapters with or without RAG.
3. **Grades them:** an LLM judge marks each answer correct or wrong (one batched call per question), plus hallucination rate, refusal rate, retrieval hit rate and MRR, latency (avg, p95) and cost.
4. **Recommends one:** metrics are weighted by your priorities, and a paired bootstrap test says whether the winner's lead is real or within noise.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/divensiyal/mindforge/blob/main/notebooks/mindforge_finetune.ipynb) Fine-tune and benchmark on a free GPU.

## Status

| Area | What | State |
|---|---|---|
| Evaluation | Synthetic Q&A, LLM judge, recall/F1, groundedness, refusals, paired bootstrap | Done |
| RAG | Chunking, BM25 / dense (fastembed bge-small) / hybrid (RRF), retrieval eval | Done |
| Fine-tuning | Leak-free split, paraphrase augmentation, LoRA training, 4-setup benchmark, Colab notebook | Done, tested in CI on a tiny model |
| App | Background jobs with progress, PDF upload, React dashboard, benchmark viewer, results export | Done |
| Ops | Docker (model baked in), Render + Vercel, CI (tests, build, container + training smoke tests), rate limits, retries | Done |

## Run it locally

Backend (Python 3.11+):

```bash
cd backend
pip install -r requirements-dev.txt -r requirements-embeddings.txt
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
| `GET /health` | Status, LLM configured, which embedder is live |
| `GET /samples` | The sample handbook |
| `POST /documents/parse` | PDF / TXT / MD upload to plain text |
| `POST /compare/jobs`, `GET /compare/jobs/{id}` | Background comparison with progress |
| `POST /compare/run` | Same, synchronous (for scripts) |
| `POST /compare/recommend` | Re-rank reports with new priorities |
| `GET /benchmarks`, `GET /benchmarks/{id}` | Published fine-tuning benchmarks |
| `POST /eval/generate`, `POST /eval/score` | Test-set generation and scoring |
| `POST /rag/index`, `/rag/search`, `/rag/answer` | RAG collections |

## Design decisions

- **Vendor-neutral.** One OpenAI-compatible client, so any provider or a local model works.
- **Fair comparison.** Every setup is scored against the same source passage, and training questions never overlap test questions.
- **Refusals aren't hallucinations.** "I don't know" is tracked as a refusal, not counted as made-up content.
- **Judged, not string-matched.** Real models answer in full sentences, which F1 punishes; an LLM judge grades meaning, with word recall as the offline fallback.
- **Noise isn't a winner.** Latency gaps under 5 ms and cost gaps under $0.0001 count as ties, and quality gaps are bootstrap-tested.

## Stack

FastAPI · Pydantic · NumPy · React + Vite · PEFT/Transformers (training) · pytest · Docker · GitHub Actions · Render · Vercel
