import { SETUPS } from "../labels.js";

const PRIORITIES = [
  { key: "quality", label: "Answer quality", hint: "How often answers match the reference" },
  { key: "faithfulness", label: "Faithfulness", hint: "Avoid making things up" },
  { key: "speed", label: "Speed", hint: "Lower average latency" },
  { key: "cost", label: "Cost", hint: "Lower token spend" },
];

export default function SetupPanel({ setups, setSetups, priorities, setPriorities }) {
  const toggle = (id) =>
    setSetups((prev) => (prev.includes(id) ? prev.filter((s) => s !== id) : [...prev, id]));

  return (
    <section className="panel">
      <h2>
        <span className="step">2</span> What to compare
      </h2>
      <fieldset>
        <legend>Setups</legend>
        {SETUPS.map((s) => (
          <label key={s.id} className="check">
            <input type="checkbox" checked={setups.includes(s.id)} onChange={() => toggle(s.id)} />
            <span>
              <strong>{s.label}</strong>
              <span className="muted"> {s.hint}</span>
            </span>
          </label>
        ))}
        <p className="muted small">
          Fine-tuned setups are trained on a GPU (see docs/TRAINING.md) and added through the API.
        </p>
      </fieldset>
      <fieldset>
        <legend>What matters to you</legend>
        {PRIORITIES.map((p) => (
          <label key={p.key} className="slider">
            <span>
              {p.label} <span className="muted small">{p.hint}</span>
            </span>
            <input
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={priorities[p.key]}
              onChange={(e) => setPriorities((prev) => ({ ...prev, [p.key]: Number(e.target.value) }))}
            />
            <output>{Math.round(priorities[p.key] * 100)}</output>
          </label>
        ))}
      </fieldset>
    </section>
  );
}
