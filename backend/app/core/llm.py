"""Minimal LLM client interface. Any OpenAI-compatible endpoint works
(Groq, OpenRouter, Together, vLLM, Ollama), so the project is not tied to one vendor.

Free tiers limit requests AND tokens per minute. One comparison makes ~60-100 calls,
so the client paces itself (RateGate) to stay under both limits instead of hammering
the API and drowning in 429s, and still retries the occasional 429 / 5xx."""

import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Protocol

import httpx

RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_RETRY_WAIT_S = 65.0  # a per-minute limit always clears within a minute


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0  # time the provider took for this call (excludes pacing waits)


class LLMClient(Protocol):
    def chat(self, system: str, user: str) -> LLMResponse: ...


class LLMError(RuntimeError):
    pass


class RateGate:
    """Sliding-window limiter for requests/minute and tokens/minute, shared by every
    thread that talks to the same provider+model. Callers reserve an estimated token
    count before the request and settle the real count afterwards."""

    def __init__(self, rpm: int = 0, tpm: int = 0, window_s: float = 60.0,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.rpm, self.tpm, self.window_s = rpm, tpm, window_s
        self._clock, self._sleep = clock, sleep
        self._events: deque[list] = deque()  # [timestamp, tokens]
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        while self._events and now - self._events[0][0] >= self.window_s:
            self._events.popleft()

    def acquire(self, est_tokens: int) -> list:
        """Block until the request fits in both budgets; returns a handle for settle()."""
        if not (self.rpm or self.tpm):
            return [self._clock(), est_tokens]
        est = min(est_tokens, self.tpm) if self.tpm else est_tokens
        while True:
            with self._lock:
                now = self._clock()
                self._prune(now)
                used = sum(e[1] for e in self._events)
                rpm_ok = not self.rpm or len(self._events) < self.rpm
                tpm_ok = not self.tpm or used + est <= self.tpm
                if rpm_ok and tpm_ok:
                    event = [now, est]
                    self._events.append(event)
                    return event
                oldest = self._events[0][0] if self._events else now
                wait = max(0.05, self.window_s - (now - oldest))
            self._sleep(min(wait, 2.0))

    def settle(self, event: list, actual_tokens: int) -> None:
        if actual_tokens > 0:
            with self._lock:
                event[1] = actual_tokens


_GATES: dict[tuple, RateGate] = {}
_GATES_LOCK = threading.Lock()


def shared_gate(key: tuple, rpm: int, tpm: int) -> RateGate:
    with _GATES_LOCK:
        if key not in _GATES:
            _GATES[key] = RateGate(rpm, tpm)
        return _GATES[key]


def _estimate_tokens(*texts: str) -> int:
    return sum(len(t) for t in texts) // 4 + 300  # prompt + room for reasoning and the answer


def _is_daily_limit(body: str) -> bool:
    return bool(re.search(r"per day|\(RPD\)|\(TPD\)", body, re.IGNORECASE))


class OpenAICompatClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        max_retries: int = 6,
        reasoning_effort: str | None = None,
        gate: RateGate | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_retries = max_retries
        self.reasoning_effort = reasoning_effort  # e.g. "low" for gpt-oss: fewer hidden tokens, faster
        self.gate = gate or RateGate()
        self._sleep = sleep
        self._http = httpx.Client(
            timeout=timeout, transport=transport, headers={"Authorization": f"Bearer {api_key}"}
        )

    def _wait(self, attempt: int, resp: httpx.Response | None) -> float:
        if resp is not None and (ra := resp.headers.get("retry-after")):
            try:
                return float(ra)
            except ValueError:
                pass
        return min(2.0 ** (attempt + 1), 30.0)  # 2, 4, 8, 16, 30 ... seconds

    def chat(self, system: str, user: str) -> LLMResponse:
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        last_error = ""
        for attempt in range(self.max_retries + 1):
            event = self.gate.acquire(_estimate_tokens(system, user))
            resp = None
            start = time.perf_counter()
            try:
                resp = self._http.post(f"{self.base_url}/chat/completions", json=payload)
            except httpx.TransportError as e:  # timeouts, dropped connections
                last_error = f"{type(e).__name__}: {e}"
            else:
                if resp.status_code < 400:
                    data = resp.json()
                    usage = data.get("usage") or {}
                    self.gate.settle(event, usage.get("total_tokens", 0))
                    return LLMResponse(
                        text=data["choices"][0]["message"].get("content") or "",
                        prompt_tokens=usage.get("prompt_tokens", 0),
                        completion_tokens=usage.get("completion_tokens", 0),
                        latency_s=time.perf_counter() - start,
                    )
                last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if resp.status_code not in RETRY_STATUSES:
                    break  # 400/401/404: retrying won't help
            if attempt < self.max_retries:
                wait = self._wait(attempt, resp)
                if wait > MAX_RETRY_WAIT_S or (resp is not None and _is_daily_limit(resp.text)):
                    raise LLMError(
                        "The LLM provider's daily limit is used up. Try again later or use another API key. "
                        f"({last_error[:160]})"
                    )
                self._sleep(wait)
        raise LLMError(f"LLM call failed: {last_error}")


class CachingLLM:
    """Reuses the answer for an identical (system, user) prompt within one run.

    Different retrievers often return the same passages, which makes the prompt
    byte-identical; at temperature 0 the second call would just repeat the first.
    The cached response keeps its original latency, so speed comparisons stay fair."""

    def __init__(self, inner: LLMClient):
        self.inner = inner
        self._cache: dict[tuple[str, str], LLMResponse] = {}
        self._locks: dict[tuple[str, str], threading.Lock] = {}
        self._guard = threading.Lock()
        self.hits = 0

    def chat(self, system: str, user: str) -> LLMResponse:
        key = (system, user)
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:  # concurrent identical prompts wait for the first instead of both calling
            if key in self._cache:
                self.hits += 1
                return self._cache[key]
            resp = self.inner.chat(system, user)
            self._cache[key] = resp
            return resp


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def client_from_env() -> OpenAICompatClient | None:
    """Returns None when no provider is configured, so callers can fall back."""
    base_url = os.getenv("MINDFORGE_LLM_BASE_URL")
    api_key = os.getenv("MINDFORGE_LLM_API_KEY")
    model = os.getenv("MINDFORGE_LLM_MODEL")
    if not (base_url and api_key and model):
        return None
    # Groq free tier: 30 requests/min and ~8K tokens/min per model. Stay just under.
    is_groq = "groq.com" in base_url
    rpm = _int_env("MINDFORGE_LLM_RPM", 28 if is_groq else 0)
    tpm = _int_env("MINDFORGE_LLM_TPM", 7500 if is_groq else 0)
    effort = os.getenv("MINDFORGE_LLM_REASONING_EFFORT") or None
    return OpenAICompatClient(
        base_url, api_key, model, reasoning_effort=effort,
        gate=shared_gate((base_url, model), rpm, tpm),
    )
