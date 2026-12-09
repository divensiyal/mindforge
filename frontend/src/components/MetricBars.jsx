import { useState } from "react";
import { label, ms, pct, qualityNote } from "../labels.js";

// Small multiples: one mini bar chart per metric, one hue, the recommended setup in the darker step.
function MetricChart({ title, note, rows, format, max, winner }) {
  const [hover, setHover] = useState(null);
  const scale = max ?? Math.max(...rows.map((r) => r.value), 1e-9);
  return (
    <figure className="metric">
      <figcaption>
        <strong>{title}</strong> <span className="muted small">{note}</span>
      </figcaption>
      <div className="bars" onMouseLeave={() => setHover(null)}>
        {rows.map((r) => (
          <div
            key={r.name}
            className="bar-row"
            onMouseEnter={() => setHover(r.name)}
            onFocus={() => setHover(r.name)}
            onBlur={() => setHover(null)}
            tabIndex={0}
          >
            <span className="bar-label">{label(r.name)}</span>
            <span className="bar-track">
              <span
                className={`bar ${r.name === winner ? "bar-win" : ""}`}
                style={{ width: `${Math.max(0, Math.min(1, r.value / scale)) * 100}%` }}
              />
            </span>
            <span className="bar-value">{format(r.value)}</span>
            {hover === r.name && (
              <span className="tooltip" role="tooltip">
                <strong>{label(r.name)}</strong>
                <br />
                {title}: {format(r.value)}
                {r.extra && (
                  <>
                    <br />
                    {r.extra}
                  </>
                )}
              </span>
            )}
          </div>
        ))}
      </div>
    </figure>
  );
}

export default function MetricBars({ reports, retrieval, winner }) {
  const rows = (fn, extra) =>
    reports.map((r) => ({ name: r.system_name, value: fn(r), extra: extra?.(r) }));
  const retrievalRows = Object.entries(retrieval).map(([name, rr]) => ({
    name,
    value: rr.hit_rate,
    extra: `MRR ${rr.mrr.toFixed(2)} at k = ${rr.k}`,
  }));

  return (
    <section className="panel">
      <h2>How each setup did</h2>
      <div className="metrics-grid" role="group" aria-label="Metric charts; the full numbers are in the results table">
        <MetricChart
          title="Answer quality"
          note={qualityNote(reports)}
          rows={rows((r) => r.quality, (r) => `Recall ${pct(r.recall)} · F1 ${pct(r.f1)}`)}
          format={pct}
          max={1}
          winner={winner}
        />
        <MetricChart
          title="Hallucination rate"
          note="lower is better"
          rows={rows((r) => r.hallucination_rate, (r) => `Groundedness ${pct(r.groundedness)}`)}
          format={pct}
          max={1}
          winner={winner}
        />
        <MetricChart
          title="Refusal rate"
          note="said “I don't know”"
          rows={rows((r) => r.abstention_rate)}
          format={pct}
          max={1}
          winner={winner}
        />
        <MetricChart
          title="Average latency"
          note="lower is better"
          rows={rows((r) => r.avg_latency_s, (r) => `p95 ${ms(r.p95_latency_s)}`)}
          format={ms}
          // Floor of 5 ms (the recommender's tie threshold) so sub-millisecond noise doesn't look like a gap.
          max={Math.max(0.005, ...reports.map((r) => r.avg_latency_s))}
          winner={winner}
        />
        {retrievalRows.length > 0 && (
          <MetricChart
            title="Retrieval hit rate"
            note="answer was in the retrieved chunks"
            rows={retrievalRows}
            format={pct}
            max={1}
            winner={winner}
          />
        )}
      </div>
    </section>
  );
}
