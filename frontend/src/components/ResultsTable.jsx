import { label, ms, pct } from "../labels.js";

export default function ResultsTable({ reports, retrieval, rec }) {
  const scoreOf = Object.fromEntries(rec.ranking.map((s) => [s.system_name, s.weighted_score]));
  const ordered = [...reports].sort((a, b) => (scoreOf[b.system_name] ?? 0) - (scoreOf[a.system_name] ?? 0));
  return (
    <section className="panel">
      <h2>Full results</h2>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th scope="col">Setup</th>
              <th scope="col">Weighted score</th>
              <th scope="col">Quality (95% CI)</th>
              <th scope="col">Answerable</th>
              <th scope="col">Trap refusals</th>
              <th scope="col">Recall</th>
              <th scope="col">F1</th>
              <th scope="col">Hallucination</th>
              <th scope="col">Unneeded refusals</th>
              <th scope="col">Avg latency</th>
              <th scope="col">Cost</th>
              <th scope="col">Retrieval hit / MRR</th>
            </tr>
          </thead>
          <tbody>
            {ordered.map((r) => {
              const rr = retrieval[r.system_name];
              return (
                <tr key={r.system_name} className={r.system_name === rec.winner ? "is-winner" : ""}>
                  <th scope="row">
                    {label(r.system_name)}
                    {r.system_name === rec.winner && <span className="badge good">Pick</span>}
                  </th>
                  <td>{(scoreOf[r.system_name] ?? 0).toFixed(2)}</td>
                  <td>
                    {pct(r.quality)}
                    {r.quality_ci?.length === 2 && (
                      <span className="muted small"> ({pct(r.quality_ci[0])}–{pct(r.quality_ci[1])})</span>
                    )}
                  </td>
                  <td>{pct(r.answerable_quality)}</td>
                  <td>{r.unanswerable_n ? pct(r.correct_refusal_rate) : "-"}</td>
                  <td>{pct(r.recall)}</td>
                  <td>{pct(r.f1)}</td>
                  <td>{pct(r.hallucination_rate)}</td>
                  <td>{pct(r.abstention_rate)}</td>
                  <td>{ms(r.avg_latency_s)}</td>
                  <td>${r.total_cost_usd.toFixed(4)}</td>
                  <td>{rr ? `${pct(rr.hit_rate)} / ${rr.mrr.toFixed(2)}` : "-"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
