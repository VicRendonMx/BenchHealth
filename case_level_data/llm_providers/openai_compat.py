"""LLM provider for any OpenAI-compatible API (OpenAI, Azure, Together, etc.).

Usage
-----
Set the ``OPENAI_API_KEY`` environment variable (or pass ``api_key`` directly),
then choose a provider:

    from llm_providers import get_provider

    # OpenAI
    provider = get_provider("openai", model="gpt-4o-mini")

    # Azure OpenAI
    provider = get_provider(
        "openai",
        model="gpt-4o-mini",
        base_url="https://<resource>.openai.azure.com/openai/deployments/<deployment>",
    )

    # Together AI (or any other OpenAI-compatible endpoint)
    provider = get_provider(
        "openai",
        model="meta-llama/Llama-3-8b-chat-hf",
        base_url="https://api.together.xyz/v1",
    )

Requires the ``openai`` package:  pip install openai
"""

from __future__ import annotations

import os

from .base import LLMProvider, Message

OPENAI_DEFAULT_MODEL = "gpt-4o-mini"
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"


class OpenAICompatProvider(LLMProvider):
    """Works with OpenAI or any drop-in-compatible API endpoint."""

    def __init__(
        self,
        model: str = OPENAI_DEFAULT_MODEL,
        base_url: str = OPENAI_DEFAULT_BASE_URL,
        api_key: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> None:
        self._model = model
        self._base_url = base_url
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self._temperature = temperature
        self._max_tokens = max_tokens

    # ------------------------------------------------------------------
    # LLMProvider interface
    # ------------------------------------------------------------------

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def model_name(self) -> str:
        return self._model

    def chat(self, messages: list[Message]) -> str:
        try:
            from openai import OpenAI  # type: ignore[import]
        except ImportError as error:
            raise ImportError(
                "The 'openai' package is required for OpenAICompatProvider. "
                "Install it with: pip install openai"
            ) from error

        client = OpenAI(api_key=self._api_key, base_url=self._base_url)
        response = client.chat.completions.create(
            model=self._model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content or ""
