import { useState } from "react";
import { label } from "../labels.js";

const money = (x) => (x >= 100 ? `$${Math.round(x).toLocaleString()}` : x >= 1 ? `$${x.toFixed(2)}` : `$${x.toFixed(4)}`);

export default function CostProjection({ reports, winner }) {
  const [perDay, setPerDay] = useState(1000);
  const anyCost = reports.some((r) => r.total_cost_usd > 0);
  return (
    <section className="panel">
      <h2>Cost at your scale</h2>
      <label className="row small">
        Questions per day{" "}
        <input
          type="number"
          min="1"
          step="100"
          value={perDay}
          onChange={(e) => setPerDay(Math.max(1, Number(e.target.value) || 1))}
          className="num-input"
        />
      </label>
      {!anyCost ? (
        <p className="muted small">No token prices for this run (demo mode or unknown model), so costs show as zero.</p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Setup</th>
                <th scope="col">Per 1,000 questions</th>
                <th scope="col">Per month</th>
                <th scope="col">Avg latency</th>
              </tr>
            </thead>
            <tbody>
              {reports.map((r) => {
                const per = r.n ? r.total_cost_usd / r.n : 0;
                return (
                  <tr key={r.system_name} className={r.system_name === winner ? "is-winner" : ""}>
                    <th scope="row">{label(r.system_name)}</th>
                    <td>{money(per * 1000)}</td>
                    <td>{money(per * perDay * 30)}</td>
                    <td>{Math.round(r.avg_latency_s * 1000)} ms</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="muted small">Token list prices; the LLM judge and question writing are one-off evaluation costs, not included.</p>
        </div>
      )}
    </section>
  );
}
