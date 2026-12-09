"""LLM backends: Ollama (primary), OpenAI-compatible local servers (MLX etc.)."""

from .base import (
    LLMBackend,
    LLMError,
    LLMModelNotFoundError,
    LLMUnavailableError,
    Message,
    StreamDone,
    TextDelta,
    ToolCall,
    ToolCallsEvent,
)
from .factory import FailoverBackend, build_llm, create_backend

__all__ = [
    "FailoverBackend",
    "LLMBackend",
    "LLMError",
    "LLMModelNotFoundError",
    "LLMUnavailableError",
    "Message",
    "StreamDone",
    "TextDelta",
    "ToolCall",
    "ToolCallsEvent",
    "build_llm",
    "create_backend",
]
