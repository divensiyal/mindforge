import { useRef, useState } from "react";
import { getSamples } from "../api.js";

export default function DocumentsPanel({ docs, setDocs, onError }) {
  const [pasted, setPasted] = useState("");
  const [loading, setLoading] = useState(false);
  const fileRef = useRef(null);

  const addDocs = (newDocs) => {
    setDocs((prev) => {
      const ids = new Set(prev.map((d) => d.id));
      return [...prev, ...newDocs.filter((d) => !ids.has(d.id))];
    });
  };

  const loadSamples = async () => {
    setLoading(true);
    try {
      addDocs(await getSamples());
    } catch (e) {
      onError(`Could not load the sample handbook: ${e.message}`);
    } finally {
      setLoading(false);
    }
  };

  const onFiles = async (files) => {
    const read = await Promise.all(
      [...files].map(async (f) => ({ id: f.name.replace(/\.(md|txt)$/i, ""), text: await f.text() }))
    );
    addDocs(read.filter((d) => d.text.trim()));
    fileRef.current.value = "";
  };

  const addPasted = () => {
    if (!pasted.trim()) return;
    addDocs([{ id: `pasted-${docs.length + 1}`, text: pasted }]);
    setPasted("");
  };

  const totalWords = docs.reduce((n, d) => n + d.text.split(/\s+/).filter(Boolean).length, 0);

  return (
    <section className="panel">
      <h2>
        <span className="step">1</span> Your documents
      </h2>
      <div className="row">
        <button className="secondary" onClick={loadSamples} disabled={loading}>
          {loading ? "Loading…" : "Load sample handbook"}
        </button>
        <button className="secondary" onClick={() => fileRef.current.click()}>
          Upload .txt / .md
        </button>
        <input
          ref={fileRef}
          type="file"
          accept=".txt,.md"
          multiple
          hidden
          onChange={(e) => onFiles(e.target.files)}
        />
      </div>
      <textarea
        value={pasted}
        onChange={(e) => setPasted(e.target.value)}
        placeholder="…or paste text here. Separate paragraphs with a blank line."
        rows={4}
      />
      <div className="row">
        <button className="secondary" onClick={addPasted} disabled={!pasted.trim()}>
          Add pasted text
        </button>
      </div>
      {docs.length > 0 && (
        <>
          <ul className="chips" aria-label="Loaded documents">
            {docs.map((d) => (
              <li key={d.id}>
                {d.id}
                <button
                  aria-label={`Remove ${d.id}`}
                  onClick={() => setDocs((prev) => prev.filter((x) => x.id !== d.id))}
                >
                  ×
                </button>
              </li>
            ))}
          </ul>
          <p className="muted">
            {docs.length} document{docs.length > 1 ? "s" : ""} · {totalWords.toLocaleString()} words
          </p>
        </>
      )}
    </section>
  );
}
