"""LLM client: Ollama request and response handling."""

import time
from dataclasses import dataclass

import requests

from llm_app.config import settings


class LLMError(Exception):
    """Raised when the model cannot be reached or returns an unusable response."""


@dataclass
class LLMResponse:
    content: str
    latency_seconds: float
    prompt_tokens: int | None = None
    output_tokens: int | None = None


class OllamaClient:
    """Minimal client for the local Ollama chat API (http://localhost:11434/api/chat)."""

    def __init__(self, base_url=None, model=None, timeout=None):
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self.model = model or settings.OLLAMA_MODEL
        self.timeout = timeout or settings.REQUEST_TIMEOUT

    def chat(self, messages, temperature=None, json_mode=False) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": settings.TEMPERATURE if temperature is None else temperature},
        }
        if json_mode:
            payload["format"] = "json"  # ask Ollama to return JSON text

        start = time.perf_counter()
        try:
            response = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
        except requests.exceptions.Timeout as exc:
            raise LLMError(f"Model request timed out after {self.timeout} s") from exc
        except requests.exceptions.ConnectionError as exc:
            raise LLMError(
                f"Cannot reach Ollama at {self.base_url}. Is Ollama running? (ollama serve)"
            ) from exc

        if response.status_code == 404:
            raise LLMError(f"Model '{self.model}' not found. Run: ollama pull {self.model}")
        if response.status_code != 200:
            raise LLMError(f"Ollama returned HTTP {response.status_code}: {response.text[:200]}")

        data = response.json()
        return LLMResponse(
            content=data.get("message", {}).get("content", ""),
            latency_seconds=time.perf_counter() - start,
            prompt_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
        )
