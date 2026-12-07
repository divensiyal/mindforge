"""Minimal LLM client interface. Any OpenAI-compatible endpoint works
(Groq, OpenRouter, Together, vLLM, Ollama), so the project is not tied to one vendor."""

import os
from dataclasses import dataclass
from typing import Protocol

import httpx


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient(Protocol):
    def chat(self, system: str, user: str) -> LLMResponse: ...


class OpenAICompatClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def chat(self, system: str, user: str) -> LLMResponse:
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage", {})
        return LLMResponse(
            text=data["choices"][0]["message"]["content"],
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )


def client_from_env() -> OpenAICompatClient | None:
    """Returns None when no provider is configured, so callers can fall back."""
    base_url = os.getenv("MINDFORGE_LLM_BASE_URL")
    api_key = os.getenv("MINDFORGE_LLM_API_KEY")
    model = os.getenv("MINDFORGE_LLM_MODEL")
    if not (base_url and api_key and model):
        return None
    return OpenAICompatClient(base_url, api_key, model)
