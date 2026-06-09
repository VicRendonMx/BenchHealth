"""Abstract interface that every LLM provider must implement."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class Message:
    role: str   # "system" | "user" | "assistant"
    content: str


class LLMProvider(ABC):
    """Send a list of messages to an LLM and get the text reply back.

    Subclasses handle all transport and authentication details; callers
    only deal with Message objects and plain strings.
    """

    @abstractmethod
    def chat(self, messages: list[Message]) -> str:
        """Return the model's reply as a plain string."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable provider identifier used in provenance metadata."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """The model identifier as understood by the provider's API."""

    @property
    def is_local(self) -> bool:
        """True when the model runs on the local machine (no external API call)."""
        return False
