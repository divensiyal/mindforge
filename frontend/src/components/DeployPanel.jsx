import { useState } from "react";
import { ask, deploy } from "../api.js";
import { DEPLOYABLE, label } from "../labels.js";

export default function DeployPanel({ winner, docs, setupConfig }) {
  const [dep, setDep] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [question, setQuestion] = useState("");
  const [chat, setChat] = useState([]);
  const [copied, setCopied] = useState(false);

  const deployable = DEPLOYABLE.includes(winner);
  const cfg = setupConfig?.[winner] ?? { chunk_size: 60, k: 3 };

  const create = async () => {
    setBusy(true);
    setError("");
    try {
      setDep(await deploy({ documents: docs, setup: winner, chunk_size: cfg.chunk_size, k: cfg.k }));
      setChat([]);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const send = async (e) => {
    e.preventDefault();
    const q = question.trim();
    if (!q) return;
    setQuestion("");
    setChat((c) => [...c, { q, pending: true }]);
    try {
      const a = await ask(dep.id, q);
      setChat((c) => c.map((m, i) => (i === c.length - 1 ? { q, a } : m)));
    } catch (err) {
      setChat((c) => c.map((m, i) => (i === c.length - 1 ? { q, error: err.message } : m)));
    }
  };

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(dep.curl);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard blocked: the command is still visible to select */
    }
  };

  return (
    <section className="panel deploy">
      <h2>Ship it</h2>
      {!deployable ? (
        <p className="muted small">
          {label(winner)} needs a GPU to serve, so it can't be deployed on this free server. The RAG setups can.
        </p>
      ) : !docs.length ? (
        <p className="muted small">Load the same documents above (for example the sample handbook) to deploy this setup.</p>
      ) : !dep ? (
        <>
          <p className="muted small">
            Turn {label(winner)} into a live question-answering API over your {docs.length} document
            {docs.length > 1 ? "s" : ""}
            {cfg.chunk_size ? `, with the tuned ${cfg.chunk_size}-word chunks and k = ${cfg.k}` : ""}. Answers come with
            the passages they were based on.
          </p>
          <button className="primary" onClick={create} disabled={busy}>
            {busy ? "Deploying…" : `Deploy ${label(winner)} as an API`}
          </button>
        </>
      ) : (
        <>
          <p className="small">
            <span className="badge good">✓ Live</span> <code>POST {dep.ask_url}</code>
          </p>
          <div className="code-row">
            <pre className="code">{dep.curl}</pre>
            <button className="secondary small-btn" onClick={copy}>
              {copied ? "Copied" : "Copy"}
            </button>
          </div>
          <p className="muted small">
            Demo deployments live in the free server's memory, so they expire after 24 hours or a server restart.
          </p>
          <div className="chat" aria-live="polite">
            {chat.map((m, i) => (
              <div key={i} className="chat-turn">
                <p className="chat-q">{m.q}</p>
                {m.pending && <p className="muted small">Thinking…</p>}
                {m.error && <p className="error small">{m.error}</p>}
                {m.a && (
                  <div className="chat-a">
                    <p>
                      {m.a.answer}{" "}
                      {m.a.refused && <span className="badge neutral">Not in the documents</span>}
                    </p>
                    {m.a.sources.length > 0 && (
                      <details>
                        <summary className="small">
                          {m.a.sources.length} source{m.a.sources.length > 1 ? "s" : ""} · {m.a.latency_s.toFixed(2)} s
                        </summary>
                        <ol className="sources">
                          {m.a.sources.map((s) => (
                            <li key={s.chunk_id}>
                              <strong>{s.doc_id}</strong> <span className="muted">{s.text}</span>
                            </li>
                          ))}
                        </ol>
                      </details>
                    )}
                  </div>
                )}
              </div>
            ))}
          </div>
          <form className="row" onSubmit={send}>
            <input
              className="text-input"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask your documents a question…"
              aria-label="Question"
              maxLength={500}
            />
            <button className="primary" type="submit" disabled={!question.trim()}>
              Ask
            </button>
          </form>
        </>
      )}
      {error && <p className="error small">{error}</p>}
    </section>
  );
}
