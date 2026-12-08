import { label } from "../labels.js";

export default function RecommendationCard({ rec, mode, nQuestions }) {
  const sig = rec.significance;
  return (
    <section className="panel recommendation" aria-live="polite">
      <p className="eyebrow">Recommendation</p>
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
          vs {label(sig.versus)}: {(sig.f1_diff * 100).toFixed(1)} F1 points (95% CI{" "}
          {(sig.ci_low * 100).toFixed(1)} to {(sig.ci_high * 100).toFixed(1)}), paired bootstrap over{" "}
          {nQuestions} questions.
        </p>
      )}
      {mode === "demo" && (
        <p className="demo-note">
          Demo mode: no LLM is configured on the server, so answers come from an offline extractive reader
          and questions are fill-in-the-blank. The pipeline is real; the absolute scores are not
          representative of a real model.
        </p>
      )}
    </section>
  );
}
