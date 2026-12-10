# Fine-tuning benchmark (free GPU)

Fine-tuning needs a GPU, so it runs on Colab or Kaggle and the results are published to the dashboard.

## The easy way: the notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/divensiyal/mindforge/blob/main/notebooks/mindforge_finetune.ipynb)

Set the runtime to **T4 GPU**, add `GROQ_API_KEY` and `GROQ_MODEL` (value: `openai/gpt-oss-20b`) as secrets, and run all cells. It writes
`data/benchmarks/<name>.json`. Commit that file and the dashboard lists it under **Fine-tuning benchmarks**.

## What the notebook runs

```bash
cd backend
pip install -r requirements.txt -r requirements-train.txt

# 1. Questions from the documents; 30% held out as the test set; 3 rewordings of each TRAINING question
python -m app.finetune.prepare --docs ../data/samples --out ../data/run1 --per-passage 8 --augment 3

# 2. LoRA adapter on Qwen2.5-1.5B-Instruct (fp32 weights + fp16 autocast, stable on T4)
python -m app.finetune.train_lora --data ../data/run1/train.jsonl --out ../models/helix-adapter --epochs 5

# 3. Base vs RAG vs fine-tuned vs fine-tuned + RAG, one model load, same held-out questions
python -m app.finetune.benchmark --docs ../data/samples --eval ../data/run1/eval.json \
    --adapter ../models/helix-adapter --out ../data/benchmarks/helix-qwen2.5-1.5b-lora.json \
    --title "Helix handbook: Qwen2.5-1.5B + LoRA"
```

## Why the comparison is fair

- **No leakage.** Test questions are split off before augmentation, and any training question that is a near-duplicate of a test question (Jaccard >= 0.8) is dropped.
- **One model, four setups.** The benchmark loads the base model once and toggles the LoRA adapter on and off, so the setups differ only in adapter and retrieval.
- **Same prompts as training.** Training and inference build prompts through one helper, so there is no template mismatch.
- **Graded by a judge.** With an LLM key set, every answer is graded correct or wrong against the reference and source passage, not by string overlap.

## Verified in CI

The `train-smoke` job runs all three steps on a tiny Qwen2 model on CPU on every push, so the training and benchmark code is tested continuously, not only on Colab.
