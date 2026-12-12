import threading

import httpx
import pytest

from app.compare.engine import spread_across_documents
from app.core.llm import CachingLLM, LLMError, LLMResponse, OpenAICompatClient, RateGate
from app.eval.schemas import EvalItem, SystemOutput
from app.rag.pipeline import BaseSystem


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_gate_paces_requests_per_minute():
    clock = FakeClock()
    gate = RateGate(rpm=3, tpm=0, clock=clock.now, sleep=clock.sleep)
    for _ in range(3):
        gate.acquire(10)
    assert clock.t == 0  # first 3 go straight through
    gate.acquire(10)
    assert 59 <= clock.t <= 61  # 4th waits for the window to slide


def test_gate_paces_tokens_per_minute_and_settles_actual_usage():
    clock = FakeClock()
    gate = RateGate(rpm=0, tpm=1000, clock=clock.now, sleep=clock.sleep)
    e = gate.acquire(900)
    gate.settle(e, 100)  # the call really used only 100 tokens
    gate.acquire(800)  # fits now: 100 + 800 <= 1000
    assert clock.t == 0
    gate.acquire(500)  # 900 + 500 > 1000 -> must wait
    assert clock.t >= 59


def test_unlimited_gate_never_waits():
    clock = FakeClock()
    gate = RateGate(clock=clock.now, sleep=clock.sleep)
    for _ in range(100):
        gate.acquire(10_000)
    assert clock.t == 0


def _client(responses, sleeps, **kw):
    calls = iter(responses)

    def handler(request):
        nxt = next(calls, None)
        if nxt is None:
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}],
                                             "usage": {"total_tokens": 50}})
        status, headers, body = nxt
        return httpx.Response(status, headers=headers, text=body)

    return OpenAICompatClient("https://api.groq.com/openai/v1", "k", "m", transport=httpx.MockTransport(handler),
                              sleep=sleeps.append, **kw)


def test_daily_limit_fails_fast_with_a_clear_message():
    sleeps = []
    body = '{"error":{"message":"Rate limit reached ... on requests per day (RPD): Limit 1000, Used 1000"}}'
    with pytest.raises(LLMError, match="daily limit"):
        _client([(429, {"retry-after": "30"}, body)], sleeps).chat("s", "u")
    assert sleeps == []


def test_huge_retry_after_fails_fast():
    sleeps = []
    with pytest.raises(LLMError, match="daily limit"):
        _client([(429, {"retry-after": "3600"}, "slow down")], sleeps).chat("s", "u")
    assert sleeps == []


def test_per_minute_429_waits_and_succeeds():
    sleeps = []
    body = "Rate limit reached on requests per minute (RPM): Limit 30, Used 30"
    resp = _client([(429, {"retry-after": "12"}, body)], sleeps).chat("s", "u")
    assert resp.text == "ok" and sleeps == [12.0] and resp.latency_s >= 0


def test_null_content_is_handled():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": None, "reasoning": "..."}}]})

    c = OpenAICompatClient("https://x/v1", "k", "m", transport=httpx.MockTransport(handler))
    assert c.chat("s", "u").text == ""


def test_caching_llm_reuses_identical_prompts_and_keeps_latency():
    calls = []

    class Slow:
        def chat(self, system, user):
            calls.append(user)
            return LLMResponse(text=f"answer to {user}", latency_s=1.5)

    c = CachingLLM(Slow())
    threads = [threading.Thread(target=c.chat, args=("s", "same")) for _ in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert calls == ["same"] and c.hits == 4
    assert c.chat("s", "same").latency_s == 1.5  # reported latency is the real call's
    c.chat("s", "other")
    assert calls == ["same", "other"]


def test_systems_report_provider_latency_not_waiting_time():
    class Waiting:
        def chat(self, system, user):
            import time
            time.sleep(0.2)  # e.g. queued in the rate limiter
            return LLMResponse(text="x", latency_s=0.01)

    out: SystemOutput = BaseSystem(Waiting())("q")
    assert out.latency_s == 0.01


def test_spread_across_documents_covers_every_document():
    items = [EvalItem(id=f"{d}{i}", doc_id=d, question=f"{d}{i}", reference_answer="a", source_passage="p")
             for d in "abcd" for i in range(5)]
    picked = spread_across_documents(items, 6)
    assert [p.doc_id for p in picked] == ["a", "b", "c", "d", "a", "b"]
    assert len(spread_across_documents(items[:2], 10)) == 2


def test_judged_hallucination_means_confidently_wrong():
    from app.eval.runner import aggregate
    from app.eval.schemas import ItemScore

    def item(i, judge, grounded, abstained=False):
        return ItemScore(item_id=str(i), exact_match=0, f1=0.2, recall=0.5, judge=judge, groundedness=grounded,
                         hallucinated=grounded < 0.5, abstained=abstained, latency_s=0.1, cost_usd=0)

    rep = aggregate("x", [item(1, 1.0, 0.2), item(2, 0.0, 0.9), item(3, 0.0, 0.0, abstained=True)])
    flags = [s.hallucinated for s in rep.items]
    assert flags == [False, True, False]  # correct paraphrase: no; wrong: yes; refusal: no
    unjudged = aggregate("y", [item(1, None, 0.2)])
    assert unjudged.items[0].hallucinated is True  # falls back to groundedness


def test_known_model_prices_apply_unless_overridden(monkeypatch):
    from app.compare.engine import _prices

    monkeypatch.delenv("MINDFORGE_PRICE_PROMPT_PER_1K", raising=False)
    monkeypatch.delenv("MINDFORGE_PRICE_COMPLETION_PER_1K", raising=False)
    assert _prices("openai/gpt-oss-20b") == (0.00017, 0.00036)
    assert _prices("unknown-model") == (0.0, 0.0)
    monkeypatch.setenv("MINDFORGE_PRICE_PROMPT_PER_1K", "0.001")
    assert _prices("openai/gpt-oss-20b")[0] == 0.001


def test_warm_up_fills_the_embedding_cache(monkeypatch):
    from app.rag import embeddings

    calls = []

    class Counting:
        def embed(self, texts):
            calls.append(len(texts))
            import numpy as np
            return np.ones((len(texts), 4), dtype=np.float32)

    embeddings.reset_embedder()
    monkeypatch.setattr(embeddings, "_build", lambda kind: (Counting(), "fake:model"))
    n = embeddings.warm_up({40: ["a b", "c d"], 80: ["a b c d"]})
    assert n == 3 and calls == [2, 1]
    embeddings.get_embedder().embed(["a b", "a b c d"])  # cache hits: no new inner calls
    assert calls == [2, 1]
    embeddings.reset_embedder()
