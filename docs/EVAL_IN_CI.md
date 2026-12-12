# MindForge as a CI quality gate ("pytest for RAG")

Changing a prompt, a model, chunking or your documents can quietly make answers worse.
The MindForge GitHub Action re-measures on every push and fails the build when answer
quality drops, hallucinations rise, or the system stops refusing questions your documents
can't answer.

```yaml
# .github/workflows/rag-eval.yml in YOUR repository
name: RAG eval
on: [push, pull_request]

jobs:
  eval:
    runs-on: ubuntu-latest
    env:
      # Optional: a real model. Without these the action runs MindForge's offline demo reader.
      MINDFORGE_LLM_BASE_URL: https://api.groq.com/openai/v1
      MINDFORGE_LLM_API_KEY: ${{ secrets.GROQ_API_KEY }}
      MINDFORGE_LLM_MODEL: openai/gpt-oss-20b
      MINDFORGE_LLM_REASONING_EFFORT: low
    steps:
      - uses: actions/checkout@v4
      - id: mindforge
        uses: divensiyal/mindforge@main
        with:
          docs: docs/handbook
          setups: base,rag-bm25,rag-hybrid
          min-quality: "0.8"
          max-hallucination: "0.1"
          min-trap-refusal: "0.8"
      - run: echo "Recommended setup: ${{ steps.mindforge.outputs.winner }}"
```

The full Markdown report lands in the run's **Summary** tab.

## Locally

```bash
cd backend
python -m app.cli run --docs ../data/samples --min-quality 0.8 --max-hallucination 0.1 --out-md report.md
echo $?   # 0 = gate passed, 1 = a threshold was missed
```
