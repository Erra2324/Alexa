"""Fallback parsing of tool calls that a model emitted as plain text.

Ollama normally parses tool calls into structured ``tool_calls``. Smaller
models (and some OpenAI-compatible servers such as ``mlx_lm.server``) still
occasionally emit the raw call as text, e.g.::

    <tool_call>{"name": "control_light", "arguments": {...}}</tool_call>
    {"name": "control_light", "parameters": {...}}
    <|python_tag|>{"name": ...}
    [TOOL_CALLS] [{"name": ...}]

Without this fallback such a call would be read aloud by the TTS. The agent
holds back any response that *starts* like a tool call and runs it through
:func:`parse_tool_calls_from_text`.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

from .base import ToolCall

_PREFIXES = ("<tool_call>", "<|python_tag|>", "[TOOL_CALLS]", "```", "<function")
_TAGGED_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def tool_prefix_state(text: str) -> str:
    """Classify the beginning of a response.

    Returns ``"tool"`` if it looks like a raw tool call, ``"prose"`` if it
    clearly is not, and ``"undecided"`` if more characters are needed.
    """
    s = text.lstrip()
    if not s:
        return "undecided"
    if s[0] in "{[":
        if s.startswith("[TOOL_CALLS]") or s[0] == "{":
            return "tool"
        # "[" might be JSON or a bracketed prose prefix such as "[Notice]".
        if len(s) < 2:
            return "undecided"
        return "tool" if s[1] in '{"\n ' or s.startswith("[TOOL_CALLS") else "prose"
    for prefix in _PREFIXES:
        if s.startswith(prefix):
            return "tool"
        if prefix.startswith(s):
            return "undecided"
    return "prose"


def _iter_json_objects(text: str) -> Iterable[Any]:
    """Yield every top-level JSON value found in ``text``."""
    decoder = json.JSONDecoder()
    i = 0
    while i < len(text):
        while i < len(text) and text[i] not in "{[":
            i += 1
        if i >= len(text):
            return
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        yield obj
        i = end


def _to_call(obj: Any, known: set[str]) -> ToolCall | None:
    if not isinstance(obj, dict):
        return None
    if "function" in obj and isinstance(obj["function"], dict):  # OpenAI-shaped
        obj = obj["function"]
    name = obj.get("name")
    if not isinstance(name, str) or (known and name not in known):
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    return ToolCall(name=name, arguments=args if isinstance(args, dict) else {})


def parse_tool_calls_from_text(text: str, known_tools: Iterable[str] = ()) -> list[ToolCall]:
    """Extract tool calls from raw model text. Returns [] if none are found."""
    known = set(known_tools)
    s = text.strip()
    fence = _FENCE_RE.match(s)
    if fence:
        s = fence.group(1)
    s = s.replace("<|python_tag|>", "").replace("[TOOL_CALLS]", "")

    chunks = [m.group(1) for m in _TAGGED_RE.finditer(s)] or [s]
    calls: list[ToolCall] = []
    for chunk in chunks:
        for obj in _iter_json_objects(chunk):
            items = obj if isinstance(obj, list) else [obj]
            for item in items:
                call = _to_call(item, known)
                if call:
                    calls.append(call)
    return calls
