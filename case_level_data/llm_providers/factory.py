"""Factory that maps provider names to concrete LLMProvider instances.

Add a new provider here when you want to support it from the CLI.
"""

from __future__ import annotations

from .base import LLMProvider
from .ollama import DEFAULT_MODEL as OLLAMA_DEFAULT_MODEL
from .ollama import OllamaProvider
from .openai_compat import OPENAI_DEFAULT_MODEL, OpenAICompatProvider

PROVIDERS: dict[str, str] = {
    "ollama": "OllamaProvider  – local, free, requires `ollama serve`",
    "openai": "OpenAICompatProvider – OpenAI API or any compatible endpoint",
}


def get_provider(name: str, model: str | None = None, **kwargs: object) -> LLMProvider:
    """Return a configured LLMProvider for the requested backend.

    Parameters
    ----------
    name:
        Provider key. Supported values: ``"ollama"``, ``"openai"``.
    model:
        Model identifier understood by the chosen provider. Falls back to
        the provider's own default when omitted.
    **kwargs:
        Extra keyword arguments forwarded to the provider constructor
        (e.g. ``base_url`` for OpenAI-compatible endpoints).
    """
    key = name.strip().lower()

    if key == "ollama":
        return OllamaProvider(model=model or OLLAMA_DEFAULT_MODEL, **kwargs)  # type: ignore[arg-type]

    if key == "openai":
        return OpenAICompatProvider(model=model or OPENAI_DEFAULT_MODEL, **kwargs)  # type: ignore[arg-type]

    supported = ", ".join(f'"{k}"' for k in PROVIDERS)
    raise ValueError(f"Unknown provider {name!r}. Supported: {supported}")
