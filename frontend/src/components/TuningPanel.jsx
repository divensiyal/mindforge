import { useState } from "react";
import { pct } from "../labels.js";

export default function TuningPanel({ tuning }) {
  const kinds = Object.keys(tuning?.retrievers ?? {});
  const [kind, setKind] = useState(kinds[0]);
  if (!tuning) return null;
  if (tuning.skipped_reason) {
    return (
      <section className="panel">
        <h2>Retrieval tuning</h2>
        <p className="muted small">
          Skipped: {tuning.skipped_reason}. Used {tuning.default_chunk_size}-word chunks and k = {tuning.default_k}.
        </p>
      </section>
    );
  }
  const t = tuning.retrievers[kind] ?? tuning.retrievers[kinds[0]];
  const sizes = [...new Set(t.grid.map((p) => p.chunk_size))].sort((a, b) => a - b);
  const ks = [...new Set(t.grid.map((p) => p.k))].sort((a, b) => a - b);
  const at = (s, k) => t.grid.find((p) => p.chunk_size === s && p.k === k);
  return (
    <section className="panel">
      <h2>Retrieval tuning</h2>
      <p className="muted small">
        Chunk size and top-k were tuned on {tuning.dev_questions} held-out questions that are not in the test set. The pick
        is the cheapest setting (fewest words sent to the model) within {Math.round(tuning.tolerance * 100)} points of the
        best hit rate.
      </p>
      <div className="row">
        {kinds.map((k) => (
          <button key={k} className={`secondary small-btn ${k === t.kind ? "is-active" : ""}`} onClick={() => setKind(k)}
            aria-pressed={k === t.kind}>
            {k}: {tuning.retrievers[k].best.chunk_size}-word chunks, k = {tuning.retrievers[k].best.k}
          </button>
        ))}
      </div>
      <div className="table-wrap">
        <table className="heat-table tuning-grid">
          <caption className="muted small">Hit rate for {t.kind}: rows are chunk size (words), columns are top-k</caption>
          <thead>
            <tr>
              <th scope="col">Chunk size</th>
              {ks.map((k) => (
                <th key={k} scope="col">
                  k = {k}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {sizes.map((s) => (
              <tr key={s}>
                <th scope="row">{s}</th>
                {ks.map((k) => {
                  const p = at(s, k);
                  const best = p && p.chunk_size === t.best.chunk_size && p.k === t.best.k;
                  const mix = Math.round((p?.hit_rate ?? 0) * 90);
                  return (
                    <td key={k} className={`heat ${mix > 65 ? "heat-strong" : ""} ${best ? "is-best" : ""}`}
                      style={{ "--mix": `${mix}%` }}
                      title={p ? `hit rate ${pct(p.hit_rate)}, MRR ${p.mrr.toFixed(2)}, ${p.context_words} context words` : ""}>
                      {p ? pct(p.hit_rate) : "-"}
                      {best && <span className="best-tag"> ✓ picked</span>}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
