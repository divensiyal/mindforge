# Training a LoRA adapter (free GPU)

Training needs a GPU, so it runs on Kaggle or Colab, not on the API server.

## 1. Prepare data (any machine, no GPU)

```bash
cd backend
# optional but recommended: a provider for better questions
export MINDFORGE_LLM_BASE_URL=https://api.groq.com/openai/v1
export MINDFORGE_LLM_API_KEY=...
export MINDFORGE_LLM_MODEL=...
python -m app.finetune.prepare --docs ../data/samples --out ../data/run1 --per-passage 6
```

This writes `train.jsonl` (training questions) and `eval.json` (held-out test questions).
The two sets never share a question, so the final comparison is fair.

## 2. Train (Colab / Kaggle, T4 GPU)

```bash
git clone https://github.com/divensiyal/mindforge && cd mindforge/backend
pip install -r requirements.txt -r requirements-train.txt
python -m app.finetune.train_lora --data ../data/run1/train.jsonl --out ../models/run1-adapter
```

Check the setup first without a GPU: add `--dry-run`.

## 3. Score it

Load the adapter with `FineTunedSystem.load(base_model, adapter_dir)` and pass it to
`run_system(...)` together with the held-out `eval.json` items. Pass
`retriever=...` to get the fine-tuned + RAG setup.

## Notes

- More training questions (`--per-passage`) usually matters more than more epochs.
- Fine-tuning teaches style and facts less reliably than retrieval for rapidly changing
  documents. That is exactly what MindForge measures.
