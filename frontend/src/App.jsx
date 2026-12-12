import { useEffect, useRef, useState } from "react";
import { API_URL, getHealth, rerank, runJob } from "./api.js";
import BenchmarksPanel from "./components/BenchmarksPanel.jsx";
import CostProjection from "./components/CostProjection.jsx";
import DeployPanel from "./components/DeployPanel.jsx";
import DiagnosisTable from "./components/DiagnosisTable.jsx";
import TuningPanel from "./components/TuningPanel.jsx";
import DocumentsPanel from "./components/DocumentsPanel.jsx";
import MetricBars from "./components/MetricBars.jsx";
import QuestionDrilldown from "./components/QuestionDrilldown.jsx";
import RecommendationCard from "./components/RecommendationCard.jsx";
import ResultsTable from "./components/ResultsTable.jsx";
import SetupPanel from "./components/SetupPanel.jsx";
import { SETUPS, label } from "./labels.js";

const DEFAULT_PRIORITIES = { quality: 0.4, faithfulness: 0.3, speed: 0.15, cost: 0.15 };

function stageLabel(stage) {
  const m = stage.match(/^Running (.+)$/);
  return m ? `Running ${label(m[1])}` : stage;
}

function Progress({ progress }) {
  const { stage, done, total, step, steps } = progress;
  const overall = steps ? (step - 1 + (total ? done / total : 0)) / steps : 0;
  return (
    <div className="progress" role="status" aria-live="polite">
      <div className="progress-text">
        <span>
          {steps ? `Step ${step} of ${steps}: ` : ""}
          {stageLabel(stage)}
        </span>
        <span className="muted">{total ? `${done}/${total}` : ""}</span>
      </div>
      <div className="progress-track">
        <div className="progress-fill" style={{ width: `${Math.round(overall * 100)}%` }} />
      </div>
    </div>
  );
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [docs, setDocs] = useState([]);
  const [setups, setSetups] = useState(SETUPS.map((s) => s.id));
  const [priorities, setPriorities] = useState(DEFAULT_PRIORITIES);
  const [result, setResult] = useState(null);
  const [rec, setRec] = useState(null);
  const [progress, setProgress] = useState(null);
  const [error, setError] = useState("");
  const resultsRef = useRef(null);
  const skipRerank = useRef(false);

  useEffect(() => {
    // A sleeping free-tier server can fail the first request; retry for about a minute.
    let cancelled = false;
    (async () => {
      for (let attempt = 0; attempt < 12 && !cancelled; attempt++) {
        try {
          const h = await getHealth();
          if (!cancelled) setHealth(h);
          return;
        } catch {
          await new Promise((r) => setTimeout(r, 5000));
        }
      }
      if (!cancelled) setHealth({ status: "down" });
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  // Moving a slider after a run re-ranks the same scores; it never reruns the models.
  useEffect(() => {
    if (!result) return;
    if (skipRerank.current) {
      skipRerank.current = false;
      return;
    }
    const t = setTimeout(() => {
      rerank(result.reports, priorities).then(setRec).catch((e) => setError(e.message));
    }, 250);
    return () => clearTimeout(t);
  }, [priorities, result]);

  const show = (r) => {
    skipRerank.current = true;
    setResult(r);
    setRec(r.recommendation);
    setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: "smooth" }), 50);
  };

  const run = async () => {
    setError("");
    setProgress({ stage: "Starting", done: 0, total: 0, step: 0, steps: 0 });
    try {
      show(await runJob({ documents: docs, setups, priorities }, setProgress));
    } catch (e) {
      setError(e.message);
    } finally {
      setProgress(null);
    }
  };

  const running = progress !== null;
  const canRun = docs.length > 0 && setups.length > 0 && !running;
  const backendDown = health?.status === "down";

  return (
    <div className="page">
      <header className="hero">
        <div>
          <p className="eyebrow">MindForge</p>
          <h1>RAG or fine-tuning? Measure it.</h1>
          <p className="lede">
            Add your documents. MindForge writes a test set from them, including trap questions they can't answer, runs
            every setup on the same questions, diagnoses why each answer failed, and tells you which to ship, with the
            statistics to back it. Then deploy the winner as an API in one click.
          </p>
        </div>
        <span className={`status-pill ${backendDown ? "down" : health?.llm_configured ? "llm" : "demo"}`}>
          {!health ? "Waking the server…" : backendDown ? "Backend offline" : health.llm_configured ? "Live LLM" : "Demo mode"}
        </span>
      </header>

      {!health && <p className="muted small">The free-tier API sleeps when idle and can take up to a minute to wake up.</p>}
      {backendDown && (
        <p className="error" role="alert">
          Can't reach the API at {API_URL}. Check that the Render service is Live and that this site's address is in
          its <code>MINDFORGE_CORS_ORIGINS</code> setting.
        </p>
      )}

      <div className="setup-grid">
        <DocumentsPanel docs={docs} setDocs={setDocs} onError={setError} />
        <SetupPanel setups={setups} setSetups={setSetups} priorities={priorities} setPriorities={setPriorities} />
      </div>

      <div className="run-bar">
        <button className="primary" onClick={run} disabled={!canRun}>
          {running ? "Running…" : "Run comparison"}
        </button>
        {!docs.length && !running && <span className="muted">Add documents first. The sample handbook is a quick start.</span>}
        {error && (
          <span className="error" role="alert">
            {error}
          </span>
        )}
      </div>
      {running && <Progress progress={progress} />}
      {running && health?.llm_configured && (
        <p className="muted small">
          Live runs pace themselves to stay inside the free API's per-minute limits, so a full comparison takes about 3 to 5
          minutes. You can leave this tab open.
        </p>
      )}

      <BenchmarksPanel onLoad={show} onError={setError} />

      {result && rec && (
        <div ref={resultsRef} className="results">
          <RecommendationCard result={result} rec={rec} />
          <MetricBars reports={result.reports} retrieval={result.retrieval} winner={rec.winner}
            setupConfig={result.setup_config} />
          <DiagnosisTable reports={result.reports} winner={rec.winner} />
          {result.tuning && <TuningPanel key={JSON.stringify(Object.keys(result.tuning.retrievers || {}))} tuning={result.tuning} />}
          <ResultsTable reports={result.reports} retrieval={result.retrieval} rec={rec} />
          <CostProjection reports={result.reports} winner={rec.winner} />
          <DeployPanel key={rec.winner + result.items.length} winner={rec.winner} docs={docs} setupConfig={result.setup_config} />
          <QuestionDrilldown key={JSON.stringify(result.reports.map((r) => r.system_name)) + result.items.length}
            items={result.items} reports={result.reports} winner={result.recommendation.winner} />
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
