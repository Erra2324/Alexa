"""Backend-neutral LLM types.

The agent only speaks in these types; each backend translates to its own wire
format. That keeps switching between Ollama and an OpenAI-compatible server
(MLX, LM Studio, llama.cpp) a one-line configuration change.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Literal, Union

Role = Literal["system", "user", "assistant", "tool"]


def new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:12]}"


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=new_call_id)


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None  # for role == "tool"
    name: str | None = None  # tool name for role == "tool"


# Stream events --------------------------------------------------------------
@dataclass
class TextDelta:
    text: str


@dataclass
class ToolCallsEvent:
    calls: list[ToolCall]


@dataclass
class StreamDone:
    metrics: dict[str, Any] = field(default_factory=dict)


StreamEvent = Union[TextDelta, ToolCallsEvent, StreamDone]


# Errors ---------------------------------------------------------------------
class LLMError(RuntimeError):
    """Generic model/backend failure."""


class LLMUnavailableError(LLMError):
    """Backend unreachable or timed out (candidate for failover)."""


class LLMModelNotFoundError(LLMError):
    """The configured model is not installed on the backend."""


# Backend interface ------------------------------------------------------------
class LLMBackend(ABC):
    name: str = "backend"
    model: str = ""

    @abstractmethod
    def stream_chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream a chat completion as :data:`StreamEvent` objects."""

    @abstractmethod
    async def health(self) -> dict[str, Any]:
        """Return ``{"ok": bool, "detail": str, ...}`` without raising."""

    async def warmup(self, messages: list[Message], tools: list[dict[str, Any]] | None = None) -> None:
        """Load the model and pre-fill the prompt cache. Optional."""

    async def loaded_models(self) -> list[str]:
        return []

    async def aclose(self) -> None:
        """Release network resources."""

    def describe(self) -> str:
        return f"{self.name}:{self.model}"
