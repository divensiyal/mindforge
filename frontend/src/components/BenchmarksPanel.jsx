import { useEffect, useRef, useState } from "react";
import { getBenchmark, getBenchmarks } from "../api.js";
import { label } from "../labels.js";

export default function BenchmarksPanel({ onLoad, onError }) {
  const [list, setList] = useState(null);
  const [loading, setLoading] = useState("");
  const importRef = useRef(null);

  useEffect(() => {
    getBenchmarks()
      .then(setList)
      .catch(() => setList([]));
  }, []);

  const open = async (id) => {
    setLoading(id);
    try {
      onLoad(await getBenchmark(id));
    } catch (e) {
      onError(e.message);
    } finally {
      setLoading("");
    }
  };

  const importFile = async (file) => {
    try {
      const data = JSON.parse(await file.text());
      if (!Array.isArray(data.reports) || !Array.isArray(data.items)) throw new Error("not a MindForge results file");
      onLoad(data);
    } catch (e) {
      onError(`Could not import ${file.name}: ${e.message}`);
    } finally {
      importRef.current.value = "";
    }
  };

  return (
    <section className="panel">
      <h2>Fine-tuning benchmarks</h2>
      <p className="muted small">
        Fine-tuning needs a GPU, so it runs offline (see the Colab notebook) and the results are published here. Each one
        compares base, RAG, LoRA fine-tuned and fine-tuned + RAG on the same model and held-out questions.
      </p>
      {list === null && <p className="muted small">Loading…</p>}
      {list?.length === 0 && <p className="muted small">No benchmarks published yet.</p>}
      <ul className="bench-list">
        {list?.map((b) => (
          <li key={b.id}>
            <div>
              <strong>{b.title}</strong>
              <span className="muted small">
                {" "}
                · {b.n_questions} questions · winner: {label(b.winner)}
              </span>
              {b.description && <p className="muted small">{b.description}</p>}
            </div>
            <button className="secondary" onClick={() => open(b.id)} disabled={!!loading}>
              {loading === b.id ? "Opening…" : "View results"}
            </button>
          </li>
        ))}
      </ul>
      <div className="row">
        <button className="secondary" onClick={() => importRef.current.click()}>
          Import results file
        </button>
        <input ref={importRef} type="file" accept=".json,application/json" hidden onChange={(e) => importFile(e.target.files[0])} />
      </div>
    </section>
  );
}
