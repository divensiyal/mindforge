export const SETUPS = [
  { id: "base", label: "Base model", hint: "No documents. The baseline everything must beat." },
  { id: "rag-bm25", label: "RAG · BM25", hint: "Keyword search, then answer from what was found." },
  { id: "rag-dense", label: "RAG · Dense", hint: "Embedding (meaning) search, then answer." },
  { id: "rag-hybrid", label: "RAG · Hybrid", hint: "Both searches fused with reciprocal rank fusion." },
];

export const label = (id) => SETUPS.find((s) => s.id === id)?.label ?? id;

export const pct = (x) => `${Math.round(x * 100)}%`;

export const ms = (seconds) => {
  const v = seconds * 1000;
  if (v < 1) return "<1 ms";
  return v < 100 ? `${v.toFixed(1)} ms` : `${Math.round(v)} ms`;
};
