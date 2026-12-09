"""The agent: one conversational turn = stream -> (tools -> stream)* -> done.

Flow of a turn::

    user text
      -> messages = [locked system prompt] + history (+ reinforcement note)
      -> LLM stream ──text──> gate ──> sentence chunker ──> persona filter ──> sink
                   └─tool calls──> registry.execute() ──> tool messages ──> next round

Key decisions
-------------
* **One turn at a time** (``asyncio.Lock``): voice, text and announcements
  share one agent, and interleaved turns would corrupt the history.
* **Gate before streaming**: if a response *starts* like a raw tool call
  (``{``, ``<tool_call>``...) it is held back and parsed instead of spoken.
  ``<think>`` blocks of reasoning models are dropped the same way.
* **System prompt rendered once per session**: identical bytes every turn keep
  Ollama's prompt cache valid; only the new user message has to be processed.
  The time-dependent part (current time) goes into the reinforcement note on
  the latest user message instead.
* **Failures speak in persona**: if the model is unreachable the user hears a
  canned in-character notice instead of silence or a stack trace.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Callable

from ..config import Settings
from ..llm.base import (
    LLMBackend,
    LLMError,
    Message,
    StreamDone,
    TextDelta,
    ToolCall,
    ToolCallsEvent,
)
from ..llm.tool_parsing import parse_tool_calls_from_text, tool_prefix_state
from ..logging_setup import InteractionLogger
from ..personality import Personality, PersonaFilter
from ..text_processing import SentenceChunker
from ..tools.base import ToolRegistry, ToolResult
from .memory import ConversationMemory

log = logging.getLogger(__name__)


class ResponseSink:
    """Receives the agent's output. Interfaces subclass this."""

    async def sentence(self, text: str) -> None:  # one filtered sentence
        pass

    async def tool_activity(self, name: str, arguments: dict[str, Any]) -> None:
        pass

    async def complete(self) -> None:  # turn finished (wait for playback here)
        pass


class CollectingSink(ResponseSink):
    def __init__(self) -> None:
        self.sentences: list[str] = []
        self.tools: list[tuple[str, dict[str, Any]]] = []

    async def sentence(self, text: str) -> None:
        self.sentences.append(text)

    async def tool_activity(self, name: str, arguments: dict[str, Any]) -> None:
        self.tools.append((name, arguments))

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


@dataclass
class TurnResult:
    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    latency: dict[str, Any] = field(default_factory=dict)


class _StreamGate:
    """Decide from the first characters whether streamed text is speech or not.

    States: ``undecided`` -> ``prose`` (pass through) | ``tool`` (hold for
    parsing) | ``thinking`` (discard until ``</think>``).
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._state = "undecided"

    def feed(self, text: str) -> str:
        if self._state == "prose":
            return text
        self._buffer += text
        while True:
            if self._state == "tool":
                return ""
            if self._state == "thinking":
                end = self._buffer.find("</think>")
                if end < 0:
                    return ""
                self._buffer = self._buffer[end + len("</think>"):]
                self._state = "undecided"
            stripped = self._buffer.lstrip()
            if not stripped:
                return ""
            if stripped.startswith("<think>"):
                self._state = "thinking"
                self._buffer = stripped[len("<think>"):]
                continue
            if "<think>".startswith(stripped) and stripped.startswith("<th"):
                return ""  # could still become <think>
            state = tool_prefix_state(stripped)
            if state == "undecided":
                return ""
            self._state = state
            if state == "prose":
                out, self._buffer = stripped, ""
                return out
            return ""

    def finish(self) -> str:
        out = "" if self._state == "thinking" else self._buffer
        self._buffer = ""
        return out


def _call_signature(call: ToolCall) -> str:
    return call.name + json.dumps(call.arguments, sort_keys=True, default=str)


class Agent:
    def __init__(
        self,
        *,
        llm: LLMBackend,
        registry: ToolRegistry,
        personality: Personality,
        settings: Settings,
        interaction_log: InteractionLogger | None = None,
        inventory_provider: Callable[[], str] | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.personality = personality
        self.settings = settings
        self.interaction_log = interaction_log
        self.inventory_provider = inventory_provider
        self.memory = ConversationMemory(
            max_turns=settings.memory.max_turns,
            max_chars=settings.memory.max_chars,
            tool_result_chars=settings.memory.tool_result_history_chars,
        )
        self.filter = PersonaFilter(personality.substitutions, enabled=settings.personality.sanitize_output)
        self._system_prompt: str | None = None
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------- session
    @property
    def busy(self) -> bool:
        return self._lock.locked()

    def system_prompt(self) -> str:
        if self._system_prompt is None:
            inventory = ""
            if self.inventory_provider:
                try:
                    inventory = self.inventory_provider()
                except Exception:  # noqa: BLE001 - inventory is optional context
                    log.exception("Could not build facility inventory")
            self._system_prompt = self.personality.build_system_prompt(inventory)
            checksum = Personality.checksum(self._system_prompt)
            log.info("Directive loaded (profile=%s, checksum=%s, %d chars)",
                     self.personality.name, checksum, len(self._system_prompt))
            if self.interaction_log:
                self.interaction_log.log(
                    "directive_loaded",
                    profile=self.personality.name,
                    checksum=checksum,
                    model=self.llm.describe(),
                    tools=self.registry.names(),
                )
        return self._system_prompt

    def reset(self) -> None:
        """Purge conversation context and re-render the directive next turn."""
        self.memory.clear()
        self._system_prompt = None

    async def warmup(self) -> None:
        messages = [Message("system", self.system_prompt()), Message("user", "Status check.")]
        await self.llm.warmup(messages, self.registry.schemas())

    def _build_messages(self) -> list[Message]:
        history = self.memory.messages()
        if self.settings.personality.reinforcement and history:
            note = self.personality.build_reinforcement(
                current_time=datetime.now().strftime("%A, %d %B %Y, %H:%M")
            )
            user_indices = [i for i, m in enumerate(history) if m.role == "user"]
            if note and user_indices:
                # Attached to a *copy* of the latest user message only; never
                # stored, so the history (and the cached prefix) stays clean.
                idx = user_indices[-1]
                history = list(history)
                history[idx] = replace(history[idx], content=f"{history[idx].content}\n\n{note}")
        return [Message("system", self.system_prompt()), *history]

    # ----------------------------------------------------------------- turn
    async def handle(
        self,
        user_text: str,
        sink: ResponseSink,
        *,
        source: str = "text",
        meta: dict[str, Any] | None = None,
    ) -> TurnResult:
        async with self._lock:
            return await self._run_turn(user_text.strip(), sink, source, meta or {})

    async def _run_turn(self, user_text: str, sink: ResponseSink, source: str, meta: dict[str, Any]) -> TurnResult:
        idle_limit = self.settings.assistant.idle_reset_minutes * 60
        if len(self.memory) and idle_limit > 0 and self.memory.idle_seconds() > idle_limit:
            log.info("Idle for %.0f s: purging conversation context", self.memory.idle_seconds())
            self.reset()

        started = time.perf_counter()
        spoken: list[str] = []
        round_spoken: list[str] = []
        tool_log: list[dict[str, Any]] = []
        metrics: dict[str, Any] = {}
        first_sentence_ms: float | None = None
        error: str | None = None
        chunker = SentenceChunker()

        async def emit(raw: str) -> None:
            nonlocal first_sentence_ms
            text = self.filter.apply(raw)
            if not text:
                return
            if first_sentence_ms is None:
                first_sentence_ms = round((time.perf_counter() - started) * 1000)
            spoken.append(text)
            round_spoken.append(text)
            await sink.sentence(text)

        self.memory.start_turn(Message("user", user_text))
        seen_calls: set[str] = set()
        try:
            for _round in range(self.settings.llm.max_tool_rounds):
                round_spoken.clear()
                gate = _StreamGate()
                calls: list[ToolCall] = []
                async for event in self.llm.stream_chat(self._build_messages(), self.registry.schemas()):
                    if isinstance(event, TextDelta):
                        for sentence in chunker.feed(gate.feed(event.text)):
                            await emit(sentence)
                    elif isinstance(event, ToolCallsEvent):
                        calls.extend(event.calls)
                    elif isinstance(event, StreamDone):
                        metrics = event.metrics

                held = gate.finish()
                if held and not calls:
                    calls = parse_tool_calls_from_text(held, self.registry.names())
                    if calls:
                        log.info("Recovered %d tool call(s) from raw model text", len(calls))
                    else:
                        for sentence in chunker.feed(held):
                            await emit(sentence)
                for sentence in chunker.flush():
                    await emit(sentence)

                if not calls:
                    self.memory.append(Message("assistant", " ".join(round_spoken)))
                    break

                self.memory.append(Message("assistant", " ".join(round_spoken), tool_calls=calls))
                for call in calls:
                    await sink.tool_activity(call.name, call.arguments)
                    signature = _call_signature(call)
                    if signature in seen_calls:
                        # Small models sometimes loop on the same call.
                        result = ToolResult(ok=False, error="Duplicate call skipped: the previous result stands. "
                                                            "Report to the operator now.")
                    else:
                        seen_calls.add(signature)
                        result = await self.registry.execute(call)
                    tool_log.append({
                        "name": call.name,
                        "arguments": call.arguments,
                        "ok": result.ok,
                        "error": result.error,
                        "duration_ms": result.duration_ms,
                        "result": result.data if result.ok else None,
                    })
                    log.info("Tool %s(%s) -> %s", call.name, call.arguments, "ok" if result.ok else result.error)
                    self.memory.append(
                        Message("tool", result.to_content(), tool_call_id=call.id, name=call.name)
                    )
            else:
                await emit(self.personality.line("tool_limit"))
                self.memory.append(Message("assistant", " ".join(round_spoken)))

            if not spoken:
                await emit(self.personality.line("empty_response"))
        except LLMError as exc:
            error = str(exc)
            log.error("LLM failure: %s", exc)
            for sentence in chunker.flush():
                await emit(sentence)
            if tool_log:
                # Actions already happened: keep them in the record.
                await emit(self.personality.line("llm_unavailable"))
                self.memory.append(Message("assistant", " ".join(round_spoken)))
            else:
                self.memory.rollback_turn()
                await emit(self.personality.line("llm_unavailable"))
        except asyncio.CancelledError:
            self.memory.rollback_turn()
            raise
        finally:
            try:
                await sink.complete()
            except Exception:  # noqa: BLE001
                log.exception("Response sink failed to complete")

        self.memory.end_turn()
        latency = {
            "first_sentence_ms": first_sentence_ms,
            "total_ms": round((time.perf_counter() - started) * 1000),
            **{k: v for k, v in meta.items() if k.endswith("_ms")},
        }
        response = " ".join(spoken)
        if self.interaction_log:
            self.interaction_log.log(
                "turn",
                source=source,
                user=user_text,
                response=response,
                tools=tool_log,
                model=getattr(self.llm, "active", self.llm).describe(),  # actual model after failover
                llm_metrics=metrics,
                latency=latency,
                error=error,
            )
        return TurnResult(text=response, tool_calls=tool_log, error=error, latency=latency)
