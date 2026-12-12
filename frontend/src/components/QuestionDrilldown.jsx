import { useMemo, useState } from "react";
import { DIAGNOSIS, diagnosisLabel, label } from "../labels.js";

const GOOD = new Set(["correct", "correct_refusal"]);

export default function QuestionDrilldown({ items, reports, winner }) {
  const [system, setSystem] = useState(winner ?? reports[0]?.system_name);
  const [filter, setFilter] = useState("all");

  const report = reports.find((r) => r.system_name === system) ?? reports[0];
  const scoreById = useMemo(() => Object.fromEntries(report.items.map((s) => [s.item_id, s])), [report]);
  const present = DIAGNOSIS.filter((d) => report.diagnosis?.[d.id]);
  const rows = items.filter((i) => {
    const s = scoreById[i.id];
    if (!s) return false;
    if (filter === "all") return true;
    if (filter === "wrong") return !GOOD.has(s.diagnosis);
    if (filter === "traps") return !i.answerable;
    return s.diagnosis === filter;
  });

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
        <label>
          Show{" "}
          <select value={filter} onChange={(e) => setFilter(e.target.value)}>
            <option value="all">All questions</option>
            <option value="wrong">Only mistakes</option>
            <option value="traps">Only trap questions</option>
            {present.map((d) => (
              <option key={d.id} value={d.id}>
                {d.label} ({report.diagnosis[d.id]})
              </option>
            ))}
          </select>
        </label>
        <span className="muted small">{rows.length} shown</span>
      </div>
      <ol className="questions">
        {rows.map((item) => {
          const s = scoreById[item.id];
          const good = GOOD.has(s.diagnosis);
          return (
            <li key={item.id} className="q">
              <p className="q-text">
                {!item.answerable && <span className="badge neutral">Trap question</span>} {item.question}
              </p>
              <dl>
                <dt>Expected</dt>
                <dd>{item.answerable ? item.reference_answer : <em>“I don't know” — {item.why_unanswerable || "the documents don't say"}</em>}</dd>
                <dt>Got</dt>
                <dd>{s.answer || <em>(empty)</em>}</dd>
              </dl>
              <span className={`badge ${good ? "status-correct" : "status-wrong"}`} title={DIAGNOSIS.find((d) => d.id === s.diagnosis)?.hint}>
                {good ? "✓" : "✕"} {diagnosisLabel(s.diagnosis)}
              </span>
              {s.quality > 0 && s.quality < 1 && <span className="muted small"> recall {Math.round(s.recall * 100)}%</span>}
              {item.answerable && (
                <details>
                  <summary>Source passage ({item.doc_id})</summary>
                  <p>{item.source_passage}</p>
                </details>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}
