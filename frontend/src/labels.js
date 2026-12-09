export const SETUPS = [
  { id: "base", label: "Base model", hint: "No documents. The baseline everything must beat." },
  { id: "rag-bm25", label: "RAG · BM25", hint: "Keyword search, then answer from what was found." },
  { id: "rag-dense", label: "RAG · Dense", hint: "Embedding (meaning) search, then answer." },
  { id: "rag-hybrid", label: "RAG · Hybrid", hint: "Both searches fused with reciprocal rank fusion." },
];

const EXTRA = {
  finetuned: "Fine-tuned (LoRA)",
  "finetuned+rag": "Fine-tuned + RAG",
};

export const label = (id) => SETUPS.find((s) => s.id === id)?.label ?? EXTRA[id] ?? id;

export const pct = (x) => (x === null || x === undefined ? "-" : `${Math.round(x * 100)}%`);

export const ms = (seconds) => {
  const v = seconds * 1000;
  if (v < 1) return "<1 ms";
  if (v < 100) return `${v.toFixed(1)} ms`;
  return v < 10000 ? `${Math.round(v)} ms` : `${(v / 1000).toFixed(1)} s`;
};

export const qualityNote = (reports) =>
  reports.every((r) => r.quality_source === "judge") ? "graded by an LLM judge" : "reference words found in the answer";
