import { useRef, useState } from "react";
import { getSamples, parseFile } from "../api.js";

const MAX_TOTAL_CHARS = 200_000;

export default function DocumentsPanel({ docs, setDocs, onError }) {
  const [pasted, setPasted] = useState("");
  const [busy, setBusy] = useState("");
  const fileRef = useRef(null);

  const addDocs = (newDocs) =>
    setDocs((prev) => {
      const ids = new Set(prev.map((d) => d.id));
      return [...prev, ...newDocs.filter((d) => !ids.has(d.id))];
    });

  const loadSamples = async () => {
    setBusy("samples");
    try {
      addDocs(await getSamples());
    } catch (e) {
      onError(`Could not load the sample handbook: ${e.message}`);
    } finally {
      setBusy("");
    }
  };

  const onFiles = async (files) => {
    setBusy("files");
    const failures = [];
    const read = [];
    for (const f of files) {
      try {
        if (/\.(md|txt|markdown)$/i.test(f.name)) {
          const text = await f.text();
          if (text.trim()) read.push({ id: f.name.replace(/\.[^.]+$/, ""), text });
        } else {
          read.push(await parseFile(f)); // PDFs are parsed on the server
        }
      } catch (e) {
        failures.push(e.message);
      }
    }
    addDocs(read);
    if (failures.length) onError(failures.join(" · "));
    fileRef.current.value = "";
    setBusy("");
  };

  const addPasted = () => {
    if (!pasted.trim()) return;
    addDocs([{ id: `pasted-${docs.length + 1}`, text: pasted }]);
    setPasted("");
  };

  const totalChars = docs.reduce((n, d) => n + d.text.length, 0);
  const totalWords = docs.reduce((n, d) => n + d.text.split(/\s+/).filter(Boolean).length, 0);

  return (
    <section className="panel">
      <h2>
        <span className="step">1</span> Your documents
      </h2>
      <div className="row">
        <button className="secondary" onClick={loadSamples} disabled={!!busy}>
          {busy === "samples" ? "Loading…" : "Load sample handbook"}
        </button>
        <button className="secondary" onClick={() => fileRef.current.click()} disabled={!!busy}>
          {busy === "files" ? "Reading files…" : "Upload PDF / TXT / MD"}
        </button>
        <input
          ref={fileRef}
          type="file"
          accept=".pdf,.txt,.md,.markdown"
          multiple
          hidden
          onChange={(e) => onFiles([...e.target.files])}
        />
      </div>
      <textarea
        value={pasted}
        onChange={(e) => setPasted(e.target.value)}
        placeholder="…or paste text here. Separate paragraphs with a blank line."
        rows={4}
        aria-label="Paste document text"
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
                <button aria-label={`Remove ${d.id}`} onClick={() => setDocs((prev) => prev.filter((x) => x.id !== d.id))}>
                  ×
                </button>
              </li>
            ))}
          </ul>
          <p className={totalChars > MAX_TOTAL_CHARS ? "error small" : "muted small"}>
            {docs.length} document{docs.length > 1 ? "s" : ""} · {totalWords.toLocaleString()} words
            {totalChars > MAX_TOTAL_CHARS && ` · over the demo limit of ${MAX_TOTAL_CHARS.toLocaleString()} characters`}
          </p>
        </>
      )}
    </section>
  );
}
