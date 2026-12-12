import { DIAGNOSIS, label } from "../labels.js";

// Heat table: setups x root causes. Shade = share of that setup's questions (one hue),
// and every cell prints its count, so the shade is never the only carrier of the value.
export default function DiagnosisTable({ reports, winner }) {
  const cats = DIAGNOSIS.filter((d) => reports.some((r) => r.diagnosis?.[d.id]));
  if (!cats.length) return null;
  const right = cats.filter((c) => c.group === "right");
  const wrong = cats.filter((c) => c.group === "wrong");
  const cell = (r, c) => {
    const n = r.diagnosis?.[c.id] ?? 0;
    const share = r.n ? n / r.n : 0;
    const mix = Math.round(share * 90);
    return (
      <td
        key={c.id}
        className={`heat ${mix > 65 ? "heat-strong" : ""}`}
        style={{ "--mix": `${mix}%` }}
        title={`${label(r.system_name)}: ${n} of ${r.n} questions (${Math.round(share * 100)}%) — ${c.hint}`}
      >
        {n}
      </td>
    );
  };
  return (
    <section className="panel">
      <h2>Why answers failed</h2>
      <p className="muted small">
        Every answer gets a root cause, worked out from whether the retriever found the passage and whether the model
        used it. Hover a column name for what it means. Shade shows the share of that setup's questions.
      </p>
      <div className="table-wrap">
        <table className="heat-table">
          <thead>
            <tr>
              <th rowSpan={2} scope="col">
                Setup
              </th>
              {right.length > 0 && (
                <th colSpan={right.length} scope="colgroup" className="group-head">
                  Right behaviour
                </th>
              )}
              {wrong.length > 0 && (
                <th colSpan={wrong.length} scope="colgroup" className="group-head">
                  Wrong, and why
                </th>
              )}
            </tr>
            <tr>
              {[...right, ...wrong].map((c) => (
                <th key={c.id} scope="col" title={c.hint} className={c.id === wrong[0]?.id ? "group-start" : ""}>
                  {c.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {reports.map((r) => (
              <tr key={r.system_name} className={r.system_name === winner ? "is-winner" : ""}>
                <th scope="row">{label(r.system_name)}</th>
                {[...right, ...wrong].map((c) => cell(r, c))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
