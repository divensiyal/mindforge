import pytest
from fastapi.testclient import TestClient

from app.compare.engine import load_samples, run_comparison
from app.compare.reader import ExtractiveReader
from app.compare.recommend import Priorities, paired_bootstrap, recommend
from app.eval import metrics
from app.eval.runner import aggregate
from app.eval.schemas import ItemScore
from app.main import app


def _report(name, f1s, latency=0.1, cost=0.0, halluc=None):
    halluc = halluc or [False] * len(f1s)
    items = [
        ItemScore(item_id=str(i), exact_match=f, f1=f, recall=f, groundedness=1.0, hallucinated=h,
                  latency_s=latency, cost_usd=cost / len(f1s))
        for i, (f, h) in enumerate(zip(f1s, halluc))
    ]
    return aggregate(name, items)


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    for v in ("MINDFORGE_LLM_BASE_URL", "MINDFORGE_LLM_API_KEY", "MINDFORGE_LLM_MODEL"):
        monkeypatch.delenv(v, raising=False)


def test_abstention_is_not_hallucination():
    assert metrics.is_abstention("I don't know.")
    assert metrics.is_abstention("")
    assert not metrics.is_abstention("24 days")


def test_reader_extracts_blank_and_refuses_without_context():
    r = ExtractiveReader()
    user = "Context:\nLost devices must be reported within 2 hours.\n\nQuestion: Fill in the blank: Lost devices must be reported within _____ hours."
    assert r.chat("", user).text == "2"
    assert r.chat("", "How many hours?").text == "I don't know"


def test_bootstrap_detects_real_gap_and_noise():
    strong = _report("strong", [1.0] * 30)
    weak = _report("weak", [0.0] * 30)
    noisy = _report("noisy", [1.0, 0.0] * 15)
    noisy2 = _report("noisy2", [0.0, 1.0] * 15)
    assert paired_bootstrap(strong, weak).significant
    assert not paired_bootstrap(noisy, noisy2).significant
    assert paired_bootstrap(_report("a", [1.0]), _report("b", [0.0])) is None


def test_priorities_change_the_winner():
    accurate_slow = _report("accurate", [0.9] * 30, latency=2.0, cost=1.0)
    rough_fast = _report("fast", [0.6] * 30, latency=0.1, cost=0.01)
    assert recommend([accurate_slow, rough_fast], Priorities(quality=1, faithfulness=0, speed=0, cost=0)).winner == "accurate"
    assert recommend([accurate_slow, rough_fast], Priorities(quality=0.1, faithfulness=0, speed=1, cost=1)).winner == "fast"


def test_tiny_latency_gaps_are_ties():
    a = _report("simple", [0.8] * 10, latency=0.0001)
    b = _report("fancy", [0.8] * 10, latency=0.00001)
    rec = recommend([a, b])
    assert rec.winner == "simple"  # microsecond noise must not decide
    assert any("within noise" in r for r in rec.reasons)


def test_comparison_on_samples_prefers_rag_over_base():
    docs = load_samples()
    assert len(docs) >= 4
    result = run_comparison(docs)
    assert result.mode == "demo"
    by = {r.system_name: r for r in result.reports}
    assert by["base"].abstention_rate == 1.0 and by["base"].hallucination_rate == 0.0
    assert by["rag-bm25"].f1 > 0.7
    assert result.recommendation.winner.startswith("rag")
    assert result.retrieval["rag-hybrid"].hit_rate > 0.8


def test_comparison_rejects_unknown_setup():
    with pytest.raises(ValueError):
        run_comparison(load_samples(), setups=["base", "magic"])


def test_compare_api():
    c = TestClient(app)
    docs = c.get("/samples").json()
    assert len(docs) >= 4
    r = c.post("/compare/run", json={"documents": docs, "setups": ["base", "rag-bm25"]})
    assert r.status_code == 200
    body = r.json()
    assert body["recommendation"]["winner"] == "rag-bm25"
    rec = c.post("/compare/recommend", json={"reports": body["reports"], "priorities": {"quality": 1}})
    assert rec.status_code == 200
    bad = c.post("/compare/run", json={"documents": docs, "setups": ["nope"]})
    assert bad.status_code == 422
    huge = c.post("/compare/run", json={"documents": [{"id": "x", "text": "a " * 150_000}]})
    assert huge.status_code == 413
    assert c.get("/health").json()["llm_configured"] is False
