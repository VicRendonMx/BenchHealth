"""LLM provider that calls a local Ollama server (http://localhost:11434)."""

from __future__ import annotations

import json
from urllib.error import URLError
from urllib.request import Request, urlopen

from .base import LLMProvider, Message

DEFAULT_OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "llama3.1:8b-instruct-q4_K_M"


class OllamaProvider(LLMProvider):
    """Sends requests to a locally running Ollama server.

    No API key required. Start the server with ``ollama serve`` before use.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        temperature: float = 0.1,
        num_ctx: int = 4096,
        timeout: int = 180,
    ) -> None:
        self._model = model
        self._base_url = base_url
        self._temperature = temperature
        self._num_ctx = num_ctx
        self._timeout = timeout

    # ------------------------------------------------------------------
    # LLMProvider interface
    # ------------------------------------------------------------------

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def is_local(self) -> bool:
        return True

    def chat(self, messages: list[Message]) -> str:
        payload = {
            "model": self._model,
            "stream": False,
            "format": "json",
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "options": {
                "temperature": self._temperature,
                "num_ctx": self._num_ctx,
            },
        }

        request = Request(
            self._base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=self._timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except URLError as error:
            raise RuntimeError(
                f"Could not reach the Ollama server at {self._base_url}. "
                "Make sure it is running with: ollama serve"
            ) from error

        return body.get("message", {}).get("content", "")
