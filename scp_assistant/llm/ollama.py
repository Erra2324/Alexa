"""Ollama backend (``/api/chat`` with streaming + native tool calling).

Notes on non-obvious choices
----------------------------
* Raw ``httpx`` instead of the ``ollama`` package: one less dependency, full
  control over timeouts and precise error mapping (connection refused vs.
  model missing vs. model without tool support).
* ``num_ctx`` is always sent. Ollama's default context window is small and it
  truncates *silently* - the first thing lost would be the system prompt.
* ``keep_alive`` keeps the model resident in unified memory between requests;
  reloading a 9 GB model costs several seconds on every cold request.
* Requires Ollama >= 0.8 (streaming together with tool calls).
"""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator

import httpx

from .base import (
    LLMBackend,
    LLMError,
    LLMModelNotFoundError,
    LLMUnavailableError,
    Message,
    StreamDone,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolCallsEvent,
    new_call_id,
)

log = logging.getLogger(__name__)


class OllamaBackend(LLMBackend):
    name = "ollama"

    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434",
        *,
        temperature: float = 0.3,
        top_p: float = 0.9,
        num_ctx: int = 8192,
        num_predict: int = 512,
        keep_alive: int | str = "30m",
        think: bool | None = None,
        request_timeout: float = 120.0,
        connect_timeout: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.options = {
            "temperature": temperature,
            "top_p": top_p,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        }
        self.keep_alive = keep_alive
        self.think = think
        self._client = httpx.AsyncClient(
            base_url=self.host,
            timeout=httpx.Timeout(request_timeout, connect=connect_timeout),
            transport=transport,
        )

    # ------------------------------------------------------------------ wire
    @staticmethod
    def _to_wire(messages: list[Message]) -> list[dict[str, Any]]:
        wire: list[dict[str, Any]] = []
        for m in messages:
            item: dict[str, Any] = {"role": m.role, "content": m.content or ""}
            if m.tool_calls:
                item["tool_calls"] = [
                    {"function": {"name": c.name, "arguments": c.arguments}} for c in m.tool_calls
                ]
            if m.role == "tool" and m.name:
                item["tool_name"] = m.name
            wire.append(item)
        return wire

    def _payload(self, messages: list[Message], tools: list[dict[str, Any]] | None, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._to_wire(messages),
            "stream": stream,
            "keep_alive": self.keep_alive,
            "options": dict(self.options),
        }
        if tools:
            payload["tools"] = tools
        if self.think is not None:
            payload["think"] = self.think
        return payload

    def _raise_for_status(self, status: int, body: str) -> None:
        try:
            detail = json.loads(body).get("error", body)
        except (json.JSONDecodeError, AttributeError):
            detail = body
        detail = str(detail)[:300]
        if status == 404 or "not found" in detail.lower():
            raise LLMModelNotFoundError(
                f"Model '{self.model}' is not installed in Ollama. Run: ollama pull {self.model}"
            )
        if "does not support tools" in detail.lower():
            raise LLMError(
                f"Model '{self.model}' does not support tool calling. "
                "Use a tool-capable model such as qwen2.5:14b or llama3.1:8b."
            )
        raise LLMError(f"Ollama returned HTTP {status}: {detail}")

    # ---------------------------------------------------------------- stream
    async def stream_chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        payload = self._payload(messages, tools, stream=True)
        calls: list[ToolCall] = []
        try:
            async with self._client.stream("POST", "/api/chat", json=payload) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    self._raise_for_status(resp.status_code, body)
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        log.debug("Skipping non-JSON line from Ollama: %r", line[:200])
                        continue
                    if "error" in chunk:
                        raise LLMError(f"Ollama error: {chunk['error']}")

                    message = chunk.get("message") or {}
                    text = message.get("content") or ""
                    if text:
                        yield TextDelta(text)
                    for raw in message.get("tool_calls") or []:
                        fn = raw.get("function") or {}
                        args = fn.get("arguments") or {}
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except json.JSONDecodeError:
                                args = {}
                        calls.append(
                            ToolCall(name=fn.get("name", ""), arguments=args, id=raw.get("id") or new_call_id())
                        )
                    if chunk.get("done"):
                        if calls:
                            yield ToolCallsEvent(calls)
                        yield StreamDone(self._metrics(chunk))
                        return
            raise LLMError("Ollama stream ended unexpectedly")
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise LLMUnavailableError(f"Ollama is not reachable at {self.host}: {exc}") from exc
        except httpx.TimeoutException as exc:
            raise LLMUnavailableError(f"Ollama request timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama transport error: {exc}") from exc

    @staticmethod
    def _metrics(chunk: dict[str, Any]) -> dict[str, Any]:
        def ms(key: str) -> float | None:
            value = chunk.get(key)
            return round(value / 1e6, 1) if isinstance(value, (int, float)) else None

        eval_count = chunk.get("eval_count") or 0
        eval_ns = chunk.get("eval_duration") or 0
        return {
            "prompt_tokens": chunk.get("prompt_eval_count"),
            "completion_tokens": eval_count,
            "prompt_ms": ms("prompt_eval_duration"),
            "load_ms": ms("load_duration"),
            "total_ms": ms("total_duration"),
            "tokens_per_s": round(eval_count / (eval_ns / 1e9), 1) if eval_ns else None,
        }

    # ------------------------------------------------------------- helpers
    async def warmup(self, messages: list[Message], tools: list[dict[str, Any]] | None = None) -> None:
        """Load the model and pre-fill Ollama's prompt cache.

        Ollama reuses the KV cache for an identical prompt prefix. Sending the
        system prompt + tool schemas once at start-up means the first real
        request only has to process the user's words.
        """
        payload = self._payload(messages, tools, stream=False)
        payload["options"]["num_predict"] = 1
        try:
            resp = await self._client.post("/api/chat", json=payload)
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(f"Warm-up failed: {exc}") from exc
        if resp.status_code != 200:
            self._raise_for_status(resp.status_code, resp.text)

    async def health(self) -> dict[str, Any]:
        try:
            version = (await self._client.get("/api/version", timeout=3)).json().get("version", "?")
            tags = (await self._client.get("/api/tags", timeout=5)).json().get("models", [])
        except Exception as exc:  # noqa: BLE001 - health must never raise
            return {"ok": False, "detail": f"Ollama not reachable at {self.host} ({exc.__class__.__name__})"}

        names = {m.get("name", "") for m in tags} | {m.get("model", "") for m in tags}
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        installed = self.model in names or wanted in names
        result: dict[str, Any] = {
            "ok": installed,
            "version": version,
            "installed_models": sorted(n for n in names if n),
            "detail": f"Ollama {version}; model '{self.model}' "
            + ("installed" if installed else f"MISSING (ollama pull {self.model})"),
        }
        if installed:
            try:
                show = (await self._client.post("/api/show", json={"model": self.model}, timeout=10)).json()
                caps = show.get("capabilities")
                if isinstance(caps, list):
                    result["capabilities"] = caps
                    if "tools" not in caps:
                        result["ok"] = False
                        result["detail"] += "; WARNING: model reports no tool-calling capability"
            except Exception:  # noqa: BLE001
                pass
        return result

    async def loaded_models(self) -> list[str]:
        try:
            data = (await self._client.get("/api/ps", timeout=3)).json()
            return [m.get("name", "") for m in data.get("models", [])]
        except Exception:  # noqa: BLE001
            return []

    async def aclose(self) -> None:
        await self._client.aclose()
