import { label } from "../labels.js";

function download(result, rec) {
  const blob = new Blob([JSON.stringify({ ...result, recommendation: rec }, null, 1)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `mindforge-results-${new Date().toISOString().slice(0, 10)}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
}

export default function RecommendationCard({ result, rec }) {
  const sig = rec.significance;
  const meta = result.meta || {};
  return (
    <section className="panel recommendation" aria-live="polite">
      <div className="rec-head">
        <p className="eyebrow">{result.mode === "benchmark" ? meta.title || "Benchmark" : "Recommendation"}</p>
        <button className="secondary small-btn" onClick={() => download(result, rec)}>
          Download results
        </button>
      </div>
      <h2 className="winner">Use {label(rec.winner)}</h2>
      <ul className="reasons">
        {rec.reasons.map((r) => (
          <li key={r}>{r}</li>
        ))}
      </ul>
      {sig && (
        <p className="sig">
          <span className={`badge ${sig.significant ? "good" : "neutral"}`}>
            {sig.significant ? "✓ Significant" : "≈ Within noise"}
          </span>{" "}
          vs {label(sig.versus)}: {(sig.quality_diff * 100).toFixed(1)} quality points (95% CI{" "}
          {(sig.ci_low * 100).toFixed(1)} to {(sig.ci_high * 100).toFixed(1)}), paired bootstrap over {result.items.length}{" "}
          questions.
        </p>
      )}
      <p className="run-meta muted small">
        {result.mode === "benchmark" && (
          <>
            Model {meta.base_model} · LoRA r={meta.lora_r ?? "?"}, {meta.epochs ?? "?"} epochs on {meta.train_examples ?? "?"}{" "}
            examples · {meta.gpu} ·{" "}
          </>
        )}
        Questions: {result.generation_method === "llm" ? "LLM-written" : "fill-in-the-blank"} · Grading:{" "}
        {result.judged ? "LLM judge" : "word recall"} · Embeddings: {result.embedder}
      </p>
      {result.mode === "demo" && (
        <p className="demo-note">
          Demo mode: no LLM is configured on the server, so answers come from an offline extractive reader and questions
          are fill-in-the-blank. The pipeline is real; the absolute scores are not representative of a real model.
        </p>
      )}
    </section>
  );
}
