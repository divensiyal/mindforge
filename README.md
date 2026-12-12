# MindForge

[![CI](https://github.com/divensiyal/mindforge/actions/workflows/ci.yml/badge.svg)](https://github.com/divensiyal/mindforge/actions/workflows/ci.yml)

**Should you use RAG, fine-tuning, or both? MindForge measures it on your documents, explains why each setup fails, and ships the winner as an API.**

**Live demo:** https://mindforge-teal.vercel.app

Teams usually guess between retrieval (RAG) and fine-tuning, then spend weeks and GPU money finding out. MindForge makes it a measurement:

1. **Writes a test set from your documents** (PDF, TXT, Markdown): answerable questions, plus **trap questions the documents can't answer**.
2. **Tunes retrieval** (chunk size × top-k per retriever) on held-out questions, never the test set.
3. **Runs every setup on the same questions:** base model, RAG with BM25 / dense (bge-small) / hybrid retrieval, and LoRA fine-tuned adapters with or without RAG.
4. **Grades and diagnoses:** an LLM judge marks each answer, and every miss gets a root cause.
5. **Recommends one** with confidence intervals and a significance test, then **deploys it** as a Q&A API with cited sources.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/divensiyal/mindforge/blob/main/notebooks/mindforge_finetune.ipynb) Fine-tune and benchmark on a free GPU.

## What makes it different

| | Typical RAG eval | MindForge |
|---|---|---|
| Questions | Only ones the docs answer | Also **trap questions** the docs can't answer: does the system say "I don't know" or invent something? |
| Failures | A score | A **root cause per answer**: retrieval miss, generation error, unneeded refusal, knowledge gap, invented answer (no extra LLM calls) |
| Retrieval settings | Hand-picked | **Auto-tuned** chunk size and top-k on a held-out dev set; picks the cheapest config within 5 points of the best recall |
| Chunking | Fixed word windows that cut sentences | **Sentence-aware** chunks with whole-sentence overlap |
| "A beats B" | Bigger number wins | **95% bootstrap CIs** per setup and a **paired bootstrap** test between the top two |
| RAG vs fine-tuning | Pick one and hope | Both on one model and the same held-out questions (LoRA benchmark notebook) |
| After the eval | Over to you | **One-click deploy** of the winner as an API with cited sources, plus a chat playground |
| Regressions | Noticed in production | A **CLI and GitHub Action** that fail the build when quality drops or hallucinations rise ([docs](docs/EVAL_IN_CI.md)) |
| Free-tier APIs | 429 errors | Request/token **pacing**, prompt caching, fast failure on daily limits |

## Status

| Area | What | State |
|---|---|---|
| Evaluation | Synthetic + trap questions, LLM judge, root-cause diagnosis, bootstrap CIs, paired significance test | Done |
| RAG | Sentence-aware chunking, BM25 / dense (fastembed bge-small) / hybrid (RRF), retrieval auto-tuner | Done |
| Fine-tuning | Leak-free split, paraphrase augmentation, LoRA training, 4-setup benchmark, Colab notebook | Done, tested in CI on a tiny model |
| App | Background jobs with progress, PDF upload, React dashboard, deploy + playground, cost projection, Markdown reports | Done |
| CI/CD | Docker (model baked in), Render + Vercel, GitHub Action eval gate (self-tested), container + training smoke tests | Done |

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
| `POST /compare/jobs`, `GET /compare/jobs/{id}` | Background comparison with progress |
| `POST /compare/run` | Same, synchronous (for scripts) |
| `POST /compare/recommend` | Re-rank reports with new priorities |
| `POST /reports/markdown` | Any result as a Markdown report |
| `POST /deployments`, `GET /deployments/{id}`, `POST /deployments/{id}/ask` | Deploy a setup and ask it questions (answers cite their sources) |
| `POST /documents/parse` | PDF / TXT / MD upload to plain text |
| `GET /benchmarks`, `GET /benchmarks/{id}` | Published fine-tuning benchmarks |
| `GET /samples` | The sample handbook |
| `POST /eval/generate`, `POST /eval/score`, `POST /rag/*` | Lower-level building blocks |

## Command line and CI

```bash
cd backend
python -m app.cli run --docs ../data/samples --min-quality 0.8 --max-hallucination 0.1 --min-trap-refusal 0.8
```

Exits 1 when a threshold is missed. The same check runs as a GitHub Action: see [docs/EVAL_IN_CI.md](docs/EVAL_IN_CI.md).

## Design decisions

- **Vendor-neutral.** One OpenAI-compatible client, so any provider or a local model works.
- **Fair comparison.** Every setup is scored against the same source passage, and training questions never overlap test questions.
- **Refusals aren't hallucinations.** "I don't know" is tracked as a refusal, not counted as made-up content.
- **Judged, not string-matched.** Real models answer in full sentences, which F1 punishes; an LLM judge grades meaning, with word recall as the offline fallback.
- **Noise isn't a winner.** Latency gaps under 5 ms and cost gaps under $0.0001 count as ties, and quality gaps are bootstrap-tested.

## Stack

FastAPI · Pydantic · NumPy · React + Vite · PEFT/Transformers (training) · pytest · Docker · GitHub Actions · Render · Vercel
