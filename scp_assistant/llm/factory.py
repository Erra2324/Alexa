"""Backend construction and automatic failover."""

from __future__ import annotations

import logging
import time
from typing import Any, AsyncIterator

from ..config import LLMConfig, LLMEndpointConfig
from .base import (
    LLMBackend,
    LLMModelNotFoundError,
    LLMUnavailableError,
    Message,
    StreamEvent,
)
from .ollama import OllamaBackend
from .openai_compat import OpenAICompatBackend

log = logging.getLogger(__name__)


def create_backend(endpoint: LLMEndpointConfig, cfg: LLMConfig) -> LLMBackend:
    """Create one backend from an endpoint section (shared tuning from ``cfg``)."""
    if endpoint.backend == "ollama":
        return OllamaBackend(
            model=endpoint.model,
            host=endpoint.host,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            num_ctx=cfg.num_ctx,
            num_predict=cfg.max_response_tokens,
            keep_alive=cfg.keep_alive,
            think=cfg.think,
            request_timeout=cfg.request_timeout,
            connect_timeout=cfg.connect_timeout,
        )
    if endpoint.backend == "openai_compat":
        return OpenAICompatBackend(
            model=endpoint.model,
            base_url=endpoint.host,
            api_key=endpoint.api_key,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_tokens=cfg.max_response_tokens,
            request_timeout=cfg.request_timeout,
            connect_timeout=cfg.connect_timeout,
        )
    raise ValueError(f"Unknown LLM backend: {endpoint.backend}")


class FailoverBackend(LLMBackend):
    """Primary backend with an automatic fallback.

    Failover only happens if the primary fails *before* producing output, so
    a half-spoken answer is never repeated by a second model. After a primary
    failure the fallback is preferred for ``cooldown`` seconds, which avoids
    paying a connection timeout on every request while the primary is down.
    """

    name = "failover"

    def __init__(self, primary: LLMBackend, fallback: LLMBackend, cooldown: float = 60.0) -> None:
        self.primary = primary
        self.fallback = fallback
        self.cooldown = cooldown
        self._primary_down_until = 0.0
        self.active: LLMBackend = primary

    @property
    def model(self) -> str:  # type: ignore[override]
        return self.active.model

    def describe(self) -> str:
        return f"{self.primary.describe()} (fallback {self.fallback.describe()})"

    async def stream_chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        order = [self.primary, self.fallback]
        if time.monotonic() < self._primary_down_until:
            order.reverse()

        last_exc: Exception | None = None
        for backend in order:
            produced = False
            try:
                async for event in backend.stream_chat(messages, tools):
                    produced = True
                    self.active = backend
                    yield event
                if backend is self.primary:
                    self._primary_down_until = 0.0
                return
            except (LLMUnavailableError, LLMModelNotFoundError) as exc:
                if produced:
                    raise
                last_exc = exc
                if backend is self.primary:
                    self._primary_down_until = time.monotonic() + self.cooldown
                log.warning("LLM backend %s failed (%s); trying next", backend.describe(), exc)
        assert last_exc is not None
        raise last_exc

    async def health(self) -> dict[str, Any]:
        primary = await self.primary.health()
        fallback = await self.fallback.health()
        return {
            "ok": primary.get("ok", False) or fallback.get("ok", False),
            "detail": f"primary: {primary.get('detail')} | fallback: {fallback.get('detail')}",
            "primary": primary,
            "fallback": fallback,
        }

    async def warmup(self, messages: list[Message], tools: list[dict[str, Any]] | None = None) -> None:
        # Only the primary is warmed: warming both would hold two models in RAM.
        await self.primary.warmup(messages, tools)

    async def loaded_models(self) -> list[str]:
        return await self.primary.loaded_models()

    async def aclose(self) -> None:
        await self.primary.aclose()
        await self.fallback.aclose()


def build_llm(cfg: LLMConfig) -> LLMBackend:
    primary = create_backend(cfg, cfg)
    if cfg.fallback.enabled:
        return FailoverBackend(primary, create_backend(cfg.fallback, cfg))
    return primary
