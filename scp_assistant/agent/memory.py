"""Conversation memory with whole-turn trimming.

History is stored as *turns* (user message + assistant/tool messages that
followed). Trimming always removes complete turns: dropping a single message
could orphan a ``tool`` result from its ``tool_calls`` request, which confuses
models and is rejected outright by OpenAI-compatible servers.
"""

from __future__ import annotations

import time

from ..llm.base import Message


class ConversationMemory:
    def __init__(self, max_turns: int = 10, max_chars: int = 16000, tool_result_chars: int = 600) -> None:
        self.max_turns = max_turns
        self.max_chars = max_chars
        self.tool_result_chars = tool_result_chars
        self._turns: list[list[Message]] = []
        self._last_activity = time.monotonic()

    def start_turn(self, user_message: Message) -> None:
        self._turns.append([user_message])
        self._last_activity = time.monotonic()

    def append(self, message: Message) -> None:
        if not self._turns:
            self._turns.append([])
        self._turns[-1].append(message)
        self._last_activity = time.monotonic()

    def rollback_turn(self) -> None:
        """Forget the current turn (used when the model failed mid-turn)."""
        if self._turns:
            self._turns.pop()

    def end_turn(self) -> None:
        """Compact tool results of the finished turn and enforce limits."""
        if self._turns:
            for msg in self._turns[-1]:
                if msg.role == "tool" and len(msg.content) > self.tool_result_chars:
                    msg.content = msg.content[: self.tool_result_chars] + "...(truncated)"
        self._trim()

    def _size(self) -> int:
        return sum(len(m.content) + 80 * len(m.tool_calls) for turn in self._turns for m in turn)

    def _trim(self) -> None:
        while len(self._turns) > 1 and (len(self._turns) > self.max_turns or self._size() > self.max_chars):
            self._turns.pop(0)

    def messages(self) -> list[Message]:
        return [m for turn in self._turns for m in turn]

    def clear(self) -> None:
        self._turns.clear()

    def idle_seconds(self) -> float:
        return time.monotonic() - self._last_activity

    def __len__(self) -> int:
        return len(self._turns)
