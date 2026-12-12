import pytest
from fastapi.testclient import TestClient

from app.compare.engine import load_samples
from app.core import ratelimit
from app.deploy.store import DeploymentStore
from app.main import app


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    for v in ("MINDFORGE_LLM_BASE_URL", "MINDFORGE_LLM_API_KEY", "MINDFORGE_LLM_MODEL"):
        monkeypatch.delenv(v, raising=False)
    ratelimit._ask_limiter._hits.clear()


def _docs():
    return [d.model_dump() for d in load_samples()]


def test_deploy_and_ask_with_cited_sources():
    c = TestClient(app)
    r = c.post("/deployments", json={"documents": _docs(), "setup": "rag-hybrid", "chunk_size": 40, "k": 2},
               headers={"x-forwarded-proto": "https"})
    assert r.status_code == 201
    dep = r.json()
    assert dep["mode"] == "demo" and dep["n_chunks"] > 0 and dep["ask_url"].startswith("https://")
    assert dep["id"] in dep["curl"]
    a = c.post(f"/deployments/{dep['id']}/ask", json={"question": "How often must passwords be rotated?"}).json()
    assert "90 days" in a["answer"] and not a["refused"]
    assert a["sources"] and a["sources"][0]["doc_id"] == "it-security" and len(a["sources"]) <= 2
    assert c.get(f"/deployments/{dep['id']}").json()["setup"] == "rag-hybrid"


def test_base_deployment_has_no_sources():
    c = TestClient(app)
    dep = c.post("/deployments", json={"documents": _docs(), "setup": "base"}).json()
    a = c.post(f"/deployments/{dep['id']}/ask", json={"question": "How many leave days?"}).json()
    assert a["refused"] and a["sources"] == []


def test_deploy_rejects_bad_requests():
    c = TestClient(app)
    assert c.post("/deployments", json={"documents": _docs(), "setup": "finetuned"}).status_code == 422
    assert c.post("/deployments", json={"documents": [], "setup": "rag-bm25"}).status_code == 422
    assert c.post("/deployments/nope/ask", json={"question": "hi"}).status_code == 404
    assert c.get("/deployments/nope").status_code == 404
    huge = [{"id": "x", "text": "word " * 50_000}]
    assert c.post("/deployments", json={"documents": huge, "setup": "rag-bm25"}).status_code == 413


def test_ask_is_rate_limited_separately(monkeypatch):
    monkeypatch.setattr(ratelimit._ask_limiter, "limit", 2)
    c = TestClient(app)
    dep = c.post("/deployments", json={"documents": _docs(), "setup": "rag-bm25"}).json()
    assert c.post(f"/deployments/{dep['id']}/ask", json={"question": "hotel cap?"}).status_code == 200
    assert c.post(f"/deployments/{dep['id']}/ask", json={"question": "hotel cap?"}).status_code == 429


def test_store_expires_and_caps_deployments():
    now = [1000.0]
    store = DeploymentStore(max_items=2, ttl_s=60, clock=lambda: now[0])
    docs = load_samples()
    a = store.create(docs, "rag-bm25", 60, 3)
    b = store.create(docs, "rag-bm25", 60, 3)
    c = store.create(docs, "rag-bm25", 60, 3)
    assert store.get(a.id) is None and store.get(b.id) and store.get(c.id)  # oldest evicted
    now[0] += 61
    assert store.get(c.id) is None  # expired
    with pytest.raises(KeyError):
        store.ask(c.id, "hi")
