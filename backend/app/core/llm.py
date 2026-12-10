"""Minimal LLM client interface. Any OpenAI-compatible endpoint works
(Groq, OpenRouter, Together, vLLM, Ollama), so the project is not tied to one vendor."""

import os
import time
from dataclasses import dataclass
from typing import Callable, Protocol

import httpx

RETRY_STATUSES = {429, 500, 502, 503, 504}


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient(Protocol):
    def chat(self, system: str, user: str) -> LLMResponse: ...


class LLMError(RuntimeError):
    pass


class OpenAICompatClient:
    """Retries rate limits (429) and server errors with exponential backoff.

    Free tiers rate-limit hard, and one comparison makes dozens of calls, so a
    single 429 must mean "wait and try again", not "crash the run"."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        max_retries: int = 5,
        reasoning_effort: str | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_retries = max_retries
        self.reasoning_effort = reasoning_effort  # e.g. "low" for gpt-oss: fewer hidden tokens, faster
        self._sleep = sleep
        self._http = httpx.Client(
            timeout=timeout, transport=transport, headers={"Authorization": f"Bearer {api_key}"}
        )

    def _wait(self, attempt: int, resp: httpx.Response | None) -> float:
        if resp is not None and (ra := resp.headers.get("retry-after")):
            try:
                return min(float(ra), 30.0)
            except ValueError:
                pass
        return min(2.0**attempt, 30.0)  # 1, 2, 4, 8, 16 ... seconds

    def chat(self, system: str, user: str) -> LLMResponse:
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        last_error = ""
        for attempt in range(self.max_retries + 1):
            resp = None
            try:
                resp = self._http.post(f"{self.base_url}/chat/completions", json=payload)
            except httpx.TransportError as e:  # timeouts, dropped connections
                last_error = f"{type(e).__name__}: {e}"
            else:
                if resp.status_code < 400:
                    data = resp.json()
                    usage = data.get("usage") or {}
                    return LLMResponse(
                        text=data["choices"][0]["message"]["content"] or "",
                        prompt_tokens=usage.get("prompt_tokens", 0),
                        completion_tokens=usage.get("completion_tokens", 0),
                    )
                last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if resp.status_code not in RETRY_STATUSES:
                    break  # 400/401/404: retrying won't help
            if attempt < self.max_retries:
                self._sleep(self._wait(attempt, resp))
        raise LLMError(f"LLM call failed: {last_error}")


def client_from_env() -> OpenAICompatClient | None:
    """Returns None when no provider is configured, so callers can fall back."""
    base_url = os.getenv("MINDFORGE_LLM_BASE_URL")
    api_key = os.getenv("MINDFORGE_LLM_API_KEY")
    model = os.getenv("MINDFORGE_LLM_MODEL")
    if not (base_url and api_key and model):
        return None
    effort = os.getenv("MINDFORGE_LLM_REASONING_EFFORT") or None
    return OpenAICompatClient(base_url, api_key, model, reasoning_effort=effort)
