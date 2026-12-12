import io
import json
import re
import time

import pytest
from fastapi.testclient import TestClient

from app.compare import engine
from app.compare.engine import load_samples, run_comparison
from app.compare.reader import ExtractiveReader
from app.core.llm import LLMResponse
from app.eval import metrics
from app.eval.generator import SYSTEM_PROMPT
from app.eval.judge import JUDGE_SYSTEM, judge_item, parse_grades
from app.eval.unanswerable import UNANSWERABLE_SYSTEM
from app.eval.runner import aggregate
from app.eval.schemas import EvalItem, ItemScore
from app.main import app
from app.rag import embeddings
from app.rag.embeddings import CachedEmbedder, embedder_info, get_embedder, reset_embedder
from app.rag.retrievers import HashingEmbedder

ITEM = EvalItem(id="1", doc_id="d", question="How many days of leave?", reference_answer="24 days",
                source_passage="Employees receive 24 days of paid leave each year.")


class FakeLiveLLM:
    """Plays all three roles a real provider plays: question writer, answerer, judge."""

    def __init__(self):
        self.calls = {"gen": 0, "answer": 0, "judge": 0}
        self._reader = ExtractiveReader()

    def chat(self, system: str, user: str) -> LLMResponse:
        if system == SYSTEM_PROMPT:
            self.calls["gen"] += 1
            passage = user.split("Passage:\n", 1)[1].split("\n\nWrite", 1)[0]
            qa = []
            for sent in re.split(r"(?<=[.])\s+", passage):
                m = re.search(r"\b(\d+)\b", sent)
                if m and len(sent.split()) > 5:
                    qa.append({"question": "Fill in the blank: " + sent.replace(m.group(1), "_____", 1),
                               "answer": m.group(1)})
            return LLMResponse(text=json.dumps(qa[:3]))
        if system == UNANSWERABLE_SYSTEM:
            self.calls["traps"] = self.calls.get("traps", 0) + 1
            return LLMResponse(text=json.dumps([
                {"question": "How many days of leave do Orion contractors get?", "doc_id": "leave-and-benefits", "why": "no contractors"},
                {"question": "What is the parking reimbursement rate for electric scooters?", "doc_id": "travel-and-expenses", "why": "not covered"},
                {"question": "Which cafeteria vendor serves the Pune office on Fridays?", "doc_id": "x", "why": "no cafeteria"},
                {"question": "Employees receive how many days of paid leave each year?", "doc_id": "leave-and-benefits", "why": "fake"},
            ]))
        if system == JUDGE_SYSTEM:
            self.calls["judge"] += 1
            ref = re.search(r"Reference answer: (.*)", user).group(1).strip().lower()
            answers = re.findall(r"^\d+\. (.*)$", user.split("Answers to grade:", 1)[1], re.M)
            return LLMResponse(text=json.dumps([int(ref in a.lower()) for a in answers]))
        self.calls["answer"] += 1
        # Answer in a full sentence, like a real model: "The answer is 24."
        short = self._reader.chat(system, user).text
        text = short if short == "I don't know" else f"According to the policy, the answer is {short}."
        return LLMResponse(text=text, prompt_tokens=200, completion_tokens=12)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for v in ("MINDFORGE_LLM_BASE_URL", "MINDFORGE_LLM_API_KEY", "MINDFORGE_LLM_MODEL", "MINDFORGE_EMBEDDER"):
        monkeypatch.delenv(v, raising=False)
    reset_embedder()
    yield
    reset_embedder()


def test_recall_is_fair_to_full_sentence_answers():
    full = "Employees get 24 days of paid leave per year."
    assert metrics.token_f1(full, "24 days") < 0.5  # F1 punishes the longer, correct answer
    assert metrics.token_recall(full, "24 days") == 1.0
    assert metrics.token_recall("24 hours", "24 days") == 0.5


def test_quality_prefers_judge_over_recall():
    s = ItemScore(item_id="1", exact_match=0, f1=0.3, recall=1.0, judge=0.0, groundedness=1,
                  hallucinated=False, latency_s=0.1, cost_usd=0)
    rep = aggregate("x", [s])
    assert rep.quality == 0.0 and rep.quality_source == "judge" and rep.judge_accuracy == 0.0
    unjudged = aggregate("y", [s.model_copy(update={"judge": None})])
    assert unjudged.quality == 1.0 and unjudged.quality_source == "recall"


def test_parse_grades_rejects_bad_replies():
    assert parse_grades("Sure: [1, 0, 1]", 3) == [1.0, 0.0, 1.0]
    assert parse_grades("[1, 0]", 3) is None
    assert parse_grades("[1, 2, 0]", 3) is None
    assert parse_grades("no list", 1) is None


def test_judge_dedupes_answers_and_zeroes_refusals():
    llm = FakeLiveLLM()
    grades = judge_item(llm, ITEM, ["It is 24 days.", "It is 24 days.", "I don't know", "12 days"])
    assert grades == [1.0, 1.0, 0.0, 0.0]
    assert llm.calls["judge"] == 1  # one call grades every setup's answer


def test_live_mode_end_to_end_with_judge_and_progress():
    llm = FakeLiveLLM()
    events = []
    result = run_comparison(load_samples(), llm=llm, on_progress=lambda *e: events.append(e))
    assert result.mode == "llm" and result.judged and result.generation_method == "llm"
    by = {r.system_name: r for r in result.reports}
    # Full-sentence answers: F1 is low, but judge-based quality sees they're right.
    assert by["rag-bm25"].quality_source == "judge"
    assert by["rag-bm25"].answerable_quality > 0.8 > by["rag-bm25"].f1
    assert by["base"].answerable_quality == 0.0 and by["base"].abstention_rate == 1.0
    # Trap questions: the base model refuses (correct); the naive fake RAG answerer quotes the
    # nearest sentence instead, and the diagnosis calls that out as an invented answer.
    assert by["base"].correct_refusal_rate == 1.0
    assert by["rag-bm25"].diagnosis.get("invented_answer", 0) >= 1
    assert llm.calls["traps"] == 1 and 2 <= by["base"].unanswerable_n <= 3
    assert by["rag-bm25"].total_cost_usd == 0.0  # no prices configured
    assert 0 < llm.calls["judge"] <= len(result.items)  # questions where every setup refused need no call
    steps = {e[3] for e in events}
    # questions, trap questions, retrieval tuning, 4 setups, grading
    assert steps == set(range(1, 9)) and events[-1][0] == "Grading answers"
    assert [e[0] for e in events if e[1] == 0][:3] == ["Writing test questions", "Writing trap questions", "Tuning retrieval"]
    assert events[-1][1] == events[-1][2]  # last stage completed


def test_embedder_falls_back_and_reports_it(monkeypatch):
    monkeypatch.setenv("MINDFORGE_EMBEDDER", "fastembed")

    def boom(kind):
        raise RuntimeError("model download blocked")

    monkeypatch.setattr(embeddings, "_build", boom)
    get_embedder()
    info = embedder_info()
    assert info["name"] == "hash" and info["fallback"] and "blocked" in info["error"]


def test_cached_embedder_embeds_each_text_once():
    calls = []

    class Counting(HashingEmbedder):
        def embed(self, texts):
            calls.append(list(texts))
            return super().embed(texts)

    ce = CachedEmbedder(Counting(), max_items=10)
    a = ce.embed(["x y", "z w", "x y"])
    b = ce.embed(["z w"])
    assert a.shape[0] == 3 and (a[1] == b[0]).all()
    assert calls == [["x y", "z w"]]


def test_jobs_api_runs_in_background_and_reports_progress():
    c = TestClient(app)
    body = {"documents": c.get("/samples").json(), "setups": ["base", "rag-bm25"]}
    r = c.post("/compare/jobs", json=body)
    assert r.status_code == 202
    job_id = r.json()["id"]
    for _ in range(100):
        job = c.get(f"/compare/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert job["status"] == "done", job.get("error")
    assert job["result"]["recommendation"]["winner"] == "rag-bm25"
    assert job["progress"]["step"] == job["progress"]["steps"] == 5  # questions, traps, tuning, 2 setups
    assert c.get("/compare/jobs/nope").status_code == 404
    assert c.post("/compare/jobs", json={**body, "setups": []}).status_code == 422


def test_job_errors_are_reported_not_lost(monkeypatch):
    from app.compare.jobs import JobStore

    def explode(**kwargs):
        raise ValueError("bad documents")

    store = JobStore(workers=1)
    job = store.submit(explode)
    for _ in range(100):
        if store.get(job.id).status == "error":
            break
        time.sleep(0.02)
    assert store.get(job.id).error == "bad documents"


def test_benchmarks_endpoint(tmp_path, monkeypatch):
    result = run_comparison(load_samples(), setups=["base", "rag-bm25"])
    result.meta.update(title="Helix handbook", description="test run")
    (tmp_path / "helix.json").write_text(result.model_dump_json())
    (tmp_path / "broken.json").write_text("{not json")
    monkeypatch.setenv("MINDFORGE_BENCHMARKS_DIR", str(tmp_path))
    c = TestClient(app)
    listing = c.get("/benchmarks").json()
    assert [b["id"] for b in listing] == ["helix"] and listing[0]["title"] == "Helix handbook"
    full = c.get("/benchmarks/helix").json()
    assert full["recommendation"]["winner"] == "rag-bm25"
    assert c.get("/benchmarks/missing").status_code == 404


def _pdf_bytes(paragraphs):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    for para in paragraphs:
        y = 800
        for line in para:
            c.drawString(72, y, line)
            y -= 16
        c.showPage()
    c.save()
    return buf.getvalue()


def test_parse_pdf_txt_and_rejections():
    c = TestClient(app)
    pdf = _pdf_bytes([["Employees receive 24 days of paid leave."], ["Passwords rotate every 90 days."]])
    r = c.post("/documents/parse", files={"file": ("policy.pdf", pdf, "application/pdf")})
    assert r.status_code == 200
    doc = r.json()
    assert doc["id"] == "policy" and "24 days" in doc["text"] and "\n\n" in doc["text"]
    t = c.post("/documents/parse", files={"file": ("notes.md", b"# Hi\n\nSome text.", "text/markdown")})
    assert t.json()["text"].startswith("# Hi")
    assert c.post("/documents/parse", files={"file": ("x.docx", b"abc", "application/octet-stream")}).status_code == 422
    assert c.post("/documents/parse", files={"file": ("bad.pdf", b"not a pdf", "application/pdf")}).status_code == 422
    empty = _pdf_bytes([[""]])
    assert c.post("/documents/parse", files={"file": ("scan.pdf", empty, "application/pdf")}).status_code == 422


def test_health_reports_embedder():
    h = TestClient(app).get("/health").json()
    assert h["embedder"]["name"] == "hash" and h["version"] == "0.6.1"
