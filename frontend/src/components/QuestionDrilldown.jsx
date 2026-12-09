import { useMemo, useState } from "react";
import { label } from "../labels.js";

export default function QuestionDrilldown({ items, reports, winner }) {
  const [system, setSystem] = useState(winner ?? reports[0]?.system_name);
  const [onlyMisses, setOnlyMisses] = useState(false);

  const report = reports.find((r) => r.system_name === system) ?? reports[0];
  const scoreById = useMemo(() => Object.fromEntries(report.items.map((s) => [s.item_id, s])), [report]);
  const rows = items.filter((i) => scoreById[i.id] && (!onlyMisses || scoreById[i.id].quality < 1));

  return (
    <section className="panel">
      <h2>Question by question</h2>
      <div className="row">
        <label>
          Setup{" "}
          <select value={report.system_name} onChange={(e) => setSystem(e.target.value)}>
            {reports.map((r) => (
              <option key={r.system_name} value={r.system_name}>
                {label(r.system_name)}
              </option>
            ))}
          </select>
        </label>
        <label className="check inline">
          <input type="checkbox" checked={onlyMisses} onChange={(e) => setOnlyMisses(e.target.checked)} />
          Only show misses
        </label>
        <span className="muted small">{rows.length} shown</span>
      </div>
      <ol className="questions">
        {rows.map((item) => {
          const s = scoreById[item.id];
          const status = s.abstained
            ? "refused"
            : s.quality >= 1
              ? "correct"
              : s.hallucinated || s.judge === 0
                ? "wrong"
                : "partial";
          return (
            <li key={item.id} className={`q q-${status}`}>
              <p className="q-text">{item.question}</p>
              <dl>
                <dt>Expected</dt>
                <dd>{item.reference_answer}</dd>
                <dt>Got</dt>
                <dd>{s.answer || <em>(empty)</em>}</dd>
              </dl>
              <span className={`badge status-${status}`}>
                {{ correct: "✓ Correct", refused: "– Refused", wrong: s.hallucinated ? "✕ Hallucinated" : "✕ Wrong", partial: "◐ Partial" }[status]}
                {status === "partial" && ` · recall ${Math.round(s.recall * 100)}%`}
              </span>
              <details>
                <summary>Source passage ({item.doc_id})</summary>
                <p>{item.source_passage}</p>
              </details>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
