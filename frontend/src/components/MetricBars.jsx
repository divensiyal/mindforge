import { useState } from "react";
import { label, ms, pct, qualityNote } from "../labels.js";

// Small multiples: one mini bar chart per metric, one hue, the recommended setup in the darker step.
// Optional r.ci = [low, high] draws a 95% confidence whisker over the bar.
function MetricChart({ title, note, rows, format, max, winner }) {
  const [hover, setHover] = useState(null);
  const scale = max ?? Math.max(...rows.map((r) => r.value), 1e-9);
  const pos = (v) => `${Math.max(0, Math.min(1, v / scale)) * 100}%`;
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
              <span className={`bar ${r.name === winner ? "bar-win" : ""}`} style={{ width: pos(r.value) }} />
              {r.ci?.length === 2 && (
                <span
                  className="whisker"
                  style={{ left: pos(r.ci[0]), width: `calc(${pos(r.ci[1])} - ${pos(r.ci[0])})` }}
                  aria-hidden="true"
                />
              )}
            </span>
            <span className="bar-value">{format(r.value)}</span>
            {hover === r.name && (
              <span className="tooltip" role="tooltip">
                <strong>{label(r.name)}</strong>
                <br />
                {title}: {format(r.value)}
                {r.ci?.length === 2 && (
                  <>
                    <br />
                    95% CI {format(r.ci[0])} to {format(r.ci[1])}
                  </>
                )}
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

export default function MetricBars({ reports, retrieval, winner, setupConfig = {} }) {
  const rows = (fn, extra, ci) =>
    reports.map((r) => ({ name: r.system_name, value: fn(r), extra: extra?.(r), ci: ci?.(r) }));
  const retrievalRows = Object.entries(retrieval).map(([name, rr]) => ({
    name,
    value: rr.hit_rate,
    extra: `MRR ${rr.mrr.toFixed(2)} · k = ${rr.k}${setupConfig[name] ? ` · ${setupConfig[name].chunk_size}-word chunks` : ""}`,
  }));
  const hasTraps = reports.some((r) => r.unanswerable_n > 0);

  return (
    <section className="panel">
      <h2>How each setup did</h2>
      <div className="metrics-grid" role="group" aria-label="Metric charts; the full numbers are in the results table">
        <MetricChart
          title="Answer quality"
          note={`${qualityNote(reports)} · whisker = 95% CI`}
          rows={rows(
            (r) => r.quality,
            (r) => `Answerable questions ${pct(r.answerable_quality)}`,
            (r) => r.quality_ci
          )}
          format={pct}
          max={1}
          winner={winner}
        />
        {hasTraps && (
          <MetricChart
            title="Trap refusals"
            note="said “I don't know” to questions the documents can't answer"
            rows={rows(
              (r) => r.correct_refusal_rate ?? 0,
              (r) => `${Math.round((r.correct_refusal_rate ?? 0) * r.unanswerable_n)} of ${r.unanswerable_n} trap questions`
            )}
            format={pct}
            max={1}
            winner={winner}
          />
        )}
        <MetricChart
          title="Hallucination rate"
          note="confidently wrong, lower is better"
          rows={rows((r) => r.hallucination_rate, (r) => `Groundedness ${pct(r.groundedness)}`)}
          format={pct}
          max={1}
          winner={winner}
        />
        <MetricChart
          title="Unneeded refusals"
          note="said “I don't know” when the answer existed"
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
