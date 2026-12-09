"""OpenAI-compatible backend for local servers (MLX, LM Studio, llama.cpp, vLLM).

This is the MLX path on Apple Silicon:

* ``mlx_lm.server --model mlx-community/Qwen2.5-14B-Instruct-4bit --port 8080``
* LM Studio (MLX engine) with its local server enabled on port 1234

Both expose ``/v1/chat/completions``. Nothing here talks to a cloud API; the
``api_key`` is only sent because some servers insist on a non-empty header.

Tool calls arrive as incremental ``delta.tool_calls`` fragments (the JSON
argument string is split across many chunks) and are re-assembled by index.
If a server does not parse tool calls at all, the agent's text fallback
(:mod:`.tool_parsing`) still catches ``<tool_call>{...}</tool_call>`` output.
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


class OpenAICompatBackend(LLMBackend):
    name = "openai_compat"

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8080/v1",
        *,
        api_key: str | None = None,
        temperature: float = 0.3,
        top_p: float = 0.9,
        max_tokens: int = 512,
        request_timeout: float = 120.0,
        connect_timeout: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.params = {"temperature": temperature, "top_p": top_p, "max_tokens": max_tokens}
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(request_timeout, connect=connect_timeout),
            headers={"Authorization": f"Bearer {api_key or 'local'}"},
            transport=transport,
        )

    @staticmethod
    def _to_wire(messages: list[Message]) -> list[dict[str, Any]]:
        wire: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "tool":
                wire.append({"role": "tool", "tool_call_id": m.tool_call_id or "", "content": m.content})
                continue
            item: dict[str, Any] = {"role": m.role, "content": m.content or ""}
            if m.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                    }
                    for c in m.tool_calls
                ]
            wire.append(item)
        return wire

    async def stream_chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._to_wire(messages),
            "stream": True,
            **self.params,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        partial: dict[int, dict[str, Any]] = {}
        finish_reason = None
        try:
            async with self._client.stream("POST", "/chat/completions", json=payload) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                    if resp.status_code == 404:
                        raise LLMModelNotFoundError(f"Model '{self.model}' not found on {self.base_url}: {body}")
                    raise LLMError(f"Server returned HTTP {resp.status_code}: {body}")
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if "error" in chunk:
                        raise LLMError(f"Server error: {chunk['error']}")
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            yield TextDelta(delta["content"])
                        for frag in delta.get("tool_calls") or []:
                            slot = partial.setdefault(frag.get("index", 0), {"id": None, "name": "", "args": ""})
                            slot["id"] = frag.get("id") or slot["id"]
                            fn = frag.get("function") or {}
                            slot["name"] += fn.get("name") or ""
                            slot["args"] += fn.get("arguments") or ""
                        finish_reason = choice.get("finish_reason") or finish_reason
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise LLMUnavailableError(f"LLM server not reachable at {self.base_url}: {exc}") from exc
        except httpx.TimeoutException as exc:
            raise LLMUnavailableError(f"LLM server timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM transport error: {exc}") from exc

        if partial:
            calls = []
            for _, slot in sorted(partial.items()):
                try:
                    args = json.loads(slot["args"]) if slot["args"].strip() else {}
                except json.JSONDecodeError:
                    log.warning("Unparseable tool arguments from server: %r", slot["args"][:200])
                    args = {}
                calls.append(ToolCall(name=slot["name"], arguments=args, id=slot["id"] or new_call_id()))
            yield ToolCallsEvent(calls)
        yield StreamDone({"finish_reason": finish_reason})

    async def health(self) -> dict[str, Any]:
        try:
            data = (await self._client.get("/models", timeout=5)).json()
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "detail": f"Server not reachable at {self.base_url} ({exc.__class__.__name__})"}
        ids = [m.get("id", "") for m in data.get("data", [])]
        ok = not ids or self.model in ids or any(self.model in i for i in ids)
        return {"ok": ok, "installed_models": ids, "detail": f"{len(ids)} model(s) served at {self.base_url}"}

    async def aclose(self) -> None:
        await self._client.aclose()
