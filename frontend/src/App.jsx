import { useEffect, useRef, useState } from "react";
import { API_URL, getHealth, rerank, runComparison } from "./api.js";
import DocumentsPanel from "./components/DocumentsPanel.jsx";
import MetricBars from "./components/MetricBars.jsx";
import QuestionDrilldown from "./components/QuestionDrilldown.jsx";
import RecommendationCard from "./components/RecommendationCard.jsx";
import ResultsTable from "./components/ResultsTable.jsx";
import SetupPanel from "./components/SetupPanel.jsx";
import { SETUPS } from "./labels.js";

const DEFAULT_PRIORITIES = { quality: 0.4, faithfulness: 0.3, speed: 0.15, cost: 0.15 };

export default function App() {
  const [health, setHealth] = useState(null);
  const [docs, setDocs] = useState([]);
  const [setups, setSetups] = useState(SETUPS.map((s) => s.id));
  const [priorities, setPriorities] = useState(DEFAULT_PRIORITIES);
  const [result, setResult] = useState(null);
  const [rec, setRec] = useState(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  const resultsRef = useRef(null);

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setHealth({ status: "down" }));
  }, []);

  // Moving a slider after a run re-ranks the same scores; it never reruns the models.
  useEffect(() => {
    if (!result) return;
    const t = setTimeout(() => {
      rerank(result.reports, priorities).then(setRec).catch((e) => setError(e.message));
    }, 250);
    return () => clearTimeout(t);
  }, [priorities, result]);

  const run = async () => {
    setError("");
    setRunning(true);
    try {
      const r = await runComparison({ documents: docs, setups, priorities });
      setResult(r);
      setRec(r.recommendation);
      setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: "smooth" }), 50);
    } catch (e) {
      setError(e.message);
    } finally {
      setRunning(false);
    }
  };

  const canRun = docs.length > 0 && setups.length > 0 && !running;
  const backendDown = health?.status === "down";

  return (
    <div className="page">
      <header className="hero">
        <div>
          <p className="eyebrow">MindForge</p>
          <h1>RAG or fine-tuning? Measure it.</h1>
          <p className="lede">
            Add your documents. MindForge writes a test set from them, runs every setup on the same
            questions, scores accuracy, hallucinations, latency and cost, and tells you which to ship, with
            the statistics to back it.
          </p>
        </div>
        <span className={`status-pill ${backendDown ? "down" : health?.llm_configured ? "llm" : "demo"}`}>
          {!health ? "Waking the server…" : backendDown ? "Backend offline" : health.llm_configured ? "Live LLM" : "Demo mode"}
        </span>
      </header>

      {!health && (
        <p className="muted small">The free-tier API sleeps when idle and can take up to a minute to wake up.</p>
      )}

      {backendDown && (
        <p className="error" role="alert">
          Can't reach the API at {API_URL}. Start it with <code>uvicorn app.main:app</code> in{" "}
          <code>backend/</code>.
        </p>
      )}

      <div className="setup-grid">
        <DocumentsPanel docs={docs} setDocs={setDocs} onError={setError} />
        <SetupPanel setups={setups} setSetups={setSetups} priorities={priorities} setPriorities={setPriorities} />
      </div>

      <div className="run-bar">
        <button className="primary" onClick={run} disabled={!canRun}>
          {running ? "Running every setup…" : "Run comparison"}
        </button>
        {!docs.length && <span className="muted">Add documents first. The sample handbook is a quick start.</span>}
        {error && (
          <span className="error" role="alert">
            {error}
          </span>
        )}
      </div>

      {result && rec && (
        <div ref={resultsRef} className="results">
          <RecommendationCard rec={rec} mode={result.mode} nQuestions={result.items.length} />
          <MetricBars reports={result.reports} retrieval={result.retrieval} winner={rec.winner} />
          <ResultsTable reports={result.reports} retrieval={result.retrieval} rec={rec} />
          <QuestionDrilldown items={result.items} reports={result.reports} winner={result.recommendation.winner} />
        </div>
      )}

      <footer className="muted small">
        Open source ·{" "}
        <a href="https://github.com/divensiyal/mindforge" target="_blank" rel="noreferrer">
          github.com/divensiyal/mindforge
        </a>
      </footer>
    </div>
  );
}
