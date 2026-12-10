import json

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.core import ratelimit
from app.core.llm import LLMError, OpenAICompatClient
from app.core.ratelimit import RateLimiter
from app.main import app

OK_BODY = {"choices": [{"message": {"content": "24 days"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}


def _client(responses, sleeps):
    """Fake provider that returns the given (status, headers) sequence, then success."""
    calls = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        nxt = next(calls, None)
        if nxt is None:
            return httpx.Response(200, json=OK_BODY)
        if nxt == "drop":
            raise httpx.ConnectError("dropped", request=request)
        status, headers = nxt
        return httpx.Response(status, headers=headers, json={"error": "x"})

    return OpenAICompatClient(
        "https://fake/v1", "key", "m", max_retries=3,
        transport=httpx.MockTransport(handler), sleep=sleeps.append,
    )


def test_retries_rate_limits_with_backoff_and_retry_after():
    sleeps = []
    resp = _client([(429, {}), (429, {"retry-after": "7"}), (503, {})], sleeps).chat("s", "u")
    assert resp.text == "24 days" and resp.prompt_tokens == 10
    assert sleeps == [2.0, 7.0, 8.0]  # backoff 2s, honours Retry-After, backoff 8s


def test_retries_dropped_connections():
    sleeps = []
    assert _client(["drop"], sleeps).chat("s", "u").text == "24 days"
    assert len(sleeps) == 1


def test_gives_up_after_max_retries():
    sleeps = []
    with pytest.raises(LLMError, match="429"):
        _client([(429, {})] * 10, sleeps).chat("s", "u")
    assert len(sleeps) == 3


def test_does_not_retry_auth_errors():
    sleeps = []
    with pytest.raises(LLMError, match="401"):
        _client([(401, {})], sleeps).chat("s", "u")
    assert sleeps == []


def test_rate_limiter_window():
    now = [0.0]
    rl = RateLimiter(limit=2, window_s=60, clock=lambda: now[0])
    rl.check("a")
    rl.check("a")
    rl.check("b")  # other IPs are independent
    with pytest.raises(HTTPException) as e:
        rl.check("a")
    assert e.value.status_code == 429 and "Retry-After" in e.value.headers
    now[0] = 61
    rl.check("a")  # window slid


def test_api_rate_limits_by_forwarded_ip(monkeypatch):
    monkeypatch.delenv("MINDFORGE_LLM_BASE_URL", raising=False)
    monkeypatch.setattr(ratelimit._limiter, "limit", 2)
    c = TestClient(app)
    docs = c.get("/samples").json()
    body = {"documents": docs, "setups": ["base", "rag-bm25"], "max_items": 5}
    ip1, ip2 = {"X-Forwarded-For": "1.1.1.1, 10.0.0.1"}, {"X-Forwarded-For": "2.2.2.2"}
    assert c.post("/compare/run", json=body, headers=ip1).status_code == 200
    assert c.post("/compare/run", json=body, headers=ip1).status_code == 200
    blocked = c.post("/compare/run", json=body, headers=ip1)
    assert blocked.status_code == 429 and "Demo limit" in blocked.json()["detail"]
    assert c.post("/compare/run", json=body, headers=ip2).status_code == 200
    assert c.get("/samples", headers=ip1).status_code == 200  # cheap endpoints stay open


def test_llm_failure_becomes_502(monkeypatch):
    class Broken:
        def chat(self, system, user):
            raise LLMError("HTTP 401: bad key")

    monkeypatch.setattr("app.api.eval.client_from_env", lambda: Broken())
    r = TestClient(app).post("/eval/generate", json={"documents": [{"id": "d", "text": "Some text here."}]})
    assert r.status_code == 502 and "bad key" in r.json()["detail"]


def test_reasoning_effort_is_sent_only_when_set():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=OK_BODY)

    for effort in (None, "low"):
        OpenAICompatClient("https://fake/v1", "k", "m", reasoning_effort=effort,
                           transport=httpx.MockTransport(handler)).chat("s", "u")
    assert "reasoning_effort" not in seen[0] and seen[1]["reasoning_effort"] == "low"


def test_cors_ignores_trailing_slash_and_supports_regex(monkeypatch):
    import importlib

    import app.main as main_mod

    monkeypatch.setenv("MINDFORGE_CORS_ORIGINS", "https://mindforge.vercel.app/")
    monkeypatch.setenv("MINDFORGE_CORS_ORIGIN_REGEX", r"https://mindforge[a-z0-9-]*\.vercel\.app")
    fresh = importlib.reload(main_mod).app
    c = TestClient(fresh)
    ok = c.get("/health", headers={"Origin": "https://mindforge.vercel.app"})
    preview = c.get("/health", headers={"Origin": "https://mindforge-abc123-diven.vercel.app"})
    other = c.get("/health", headers={"Origin": "https://evil.example"})
    assert ok.headers.get("access-control-allow-origin") == "https://mindforge.vercel.app"
    assert preview.headers.get("access-control-allow-origin") == "https://mindforge-abc123-diven.vercel.app"
    assert "access-control-allow-origin" not in other.headers
    monkeypatch.delenv("MINDFORGE_CORS_ORIGINS")
    monkeypatch.delenv("MINDFORGE_CORS_ORIGIN_REGEX")
    importlib.reload(main_mod)
