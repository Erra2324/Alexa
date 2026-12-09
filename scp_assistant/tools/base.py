"""Tool framework: definition, schema generation, argument coercion, execution.

Adding a tool is meant to be trivial::

    def register(registry: ToolRegistry, ctx: ToolContext) -> None:
        @registry.tool(description="Return the current moon phase.")
        async def get_moon_phase(
            date: Annotated[str, "ISO date, e.g. 2026-12-24"] | None = None,
        ) -> dict:
            ...

The JSON schema the model sees is derived from the signature: ``Annotated``
strings become parameter descriptions, ``Literal[...]`` becomes an ``enum``,
parameters without default are ``required``.

Execution is defensive because small local models make predictable mistakes:
numbers sent as strings, booleans as ``"true"``, enum values in the wrong
case, hallucinated extra parameters. Those are repaired here instead of
failing the call; genuine errors are returned *to the model* as a structured
error so it can explain the failure in persona instead of crashing.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import logging
import time
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Awaitable, Callable, Literal, Optional, Union, get_args, get_origin

from ..llm.base import ToolCall

log = logging.getLogger(__name__)

ToolHandler = Callable[..., Awaitable[Any]]


class ToolError(Exception):
    """An expected, explainable tool failure. The message is shown to the model."""


@dataclass
class ToolResult:
    ok: bool
    data: Any = None
    error: str | None = None
    duration_ms: float = 0.0

    def to_content(self, max_chars: int = 6000) -> str:
        payload = {"status": "ok", "result": self.data} if self.ok else {"status": "error", "error": self.error}
        text = json.dumps(payload, ensure_ascii=False, default=str)
        if len(text) > max_chars:
            text = text[: max_chars - 20] + '..."(truncated)"}'
        return text


@dataclass
class ToolContext:
    """Shared services handed to tool modules at registration time."""

    settings: Any
    data_dir: Path
    ha: Any = None  # HomeAssistantClient | None
    llm: Any = None  # LLMBackend | None (for status reporting)
    personality: Any = None
    announce: Callable[[str], None] = lambda text: None
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    timeout: float | None = None

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


# --------------------------------------------------------------------------- #
# Schema generation from Python signatures
# --------------------------------------------------------------------------- #
_UNION_TYPES = (Union, getattr(types, "UnionType", Union))


def _type_to_schema(tp: Any) -> dict[str, Any]:
    origin = get_origin(tp)
    if origin is Annotated:
        return _type_to_schema(get_args(tp)[0])
    if origin in _UNION_TYPES:
        non_none = [a for a in get_args(tp) if a is not type(None)]
        if len(non_none) == 1:
            return _type_to_schema(non_none[0])
        return {"anyOf": [_type_to_schema(a) for a in non_none]}
    if origin is Literal:
        values = list(get_args(tp))
        kind = "integer" if all(isinstance(v, int) for v in values) else "string"
        return {"type": kind, "enum": values}
    if origin in (list, typing.List):
        args = get_args(tp)
        return {"type": "array", "items": _type_to_schema(args[0]) if args else {}}
    if origin in (dict, typing.Dict) or tp is dict:
        return {"type": "object"}
    mapping = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array"}
    return {"type": mapping.get(tp, "string")}


def schema_from_function(fn: Callable[..., Any]) -> dict[str, Any]:
    hints = typing.get_type_hints(fn, include_extras=True)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, param in inspect.signature(fn).parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        hint = hints.get(name, str)
        schema = _type_to_schema(hint)
        description = _annotated_description(hint)
        if description:
            schema["description"] = description
        properties[name] = schema
        if param.default is inspect.Parameter.empty:
            required.append(name)
    return {"type": "object", "properties": properties, "required": required}


def _annotated_description(hint: Any) -> str:
    """Find the first string metadata in an ``Annotated`` hint (also inside Optional)."""
    if get_origin(hint) is Annotated:
        return next((m for m in get_args(hint)[1:] if isinstance(m, str)), "")
    if get_origin(hint) in _UNION_TYPES:
        for arg in get_args(hint):
            desc = _annotated_description(arg)
            if desc:
                return desc
    return ""


# --------------------------------------------------------------------------- #
# Argument coercion
# --------------------------------------------------------------------------- #
def _coerce_value(name: str, value: Any, schema: dict[str, Any]) -> Any:
    if "anyOf" in schema:
        for option in schema["anyOf"]:
            try:
                return _coerce_value(name, value, option)
            except ToolError:
                continue
        raise ToolError(f"Parameter '{name}' has an invalid value: {value!r}")

    kind = schema.get("type")
    try:
        if kind == "integer":
            if isinstance(value, bool):
                raise ValueError
            value = int(round(float(value)))
        elif kind == "number":
            value = float(value)
        elif kind == "boolean":
            if isinstance(value, str):
                lowered = value.strip().lower()
                if lowered not in {"true", "false", "yes", "no", "1", "0", "on", "off"}:
                    raise ValueError
                value = lowered in {"true", "yes", "1", "on"}
            else:
                value = bool(value)
        elif kind == "string" and not isinstance(value, str):
            value = str(value)
        elif kind == "array" and not isinstance(value, list):
            value = [value]
    except (TypeError, ValueError):
        raise ToolError(f"Parameter '{name}' must be of type {kind}, got {value!r}") from None

    enum = schema.get("enum")
    if enum is not None and value not in enum:
        lookup = {str(e).lower().replace(" ", "_"): e for e in enum}
        key = str(value).strip().lower().replace(" ", "_")
        if key in lookup:
            value = lookup[key]
        else:
            raise ToolError(f"Parameter '{name}' must be one of {enum}, got {value!r}")
    return value


def coerce_arguments(tool: Tool, arguments: dict[str, Any]) -> dict[str, Any]:
    props: dict[str, Any] = tool.parameters.get("properties", {})
    clean: dict[str, Any] = {}
    for key, value in (arguments or {}).items():
        if key not in props:
            log.debug("Dropping unknown argument %r for tool %s", key, tool.name)
            continue
        if value is None or (isinstance(value, str) and value.strip().lower() in {"", "null", "none"}):
            continue  # treat as "not provided"
        clean[key] = _coerce_value(key, value, props[key])
    missing = [r for r in tool.parameters.get("required", []) if r not in clean]
    if missing:
        raise ToolError(f"Missing required parameter(s): {', '.join(missing)}")
    return clean


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
class ToolRegistry:
    def __init__(self, default_timeout: float = 15.0, disabled: list[str] | None = None) -> None:
        self.default_timeout = default_timeout
        self.disabled = set(disabled or [])
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self.disabled:
            log.info("Tool %s disabled by configuration", tool.name)
            return
        if tool.name in self._tools:
            log.warning("Tool %s registered twice; keeping the latest definition", tool.name)
        self._tools[tool.name] = tool

    def tool(
        self,
        name: str | None = None,
        description: str | None = None,
        timeout: float | None = None,
    ) -> Callable[[ToolHandler], ToolHandler]:
        """Decorator: register an async function as a tool."""

        def decorator(fn: ToolHandler) -> ToolHandler:
            if not inspect.iscoroutinefunction(fn):
                raise TypeError(f"Tool handler {fn.__name__} must be 'async def'")
            desc = description or inspect.getdoc(fn) or fn.__name__
            self.register(
                Tool(
                    name=name or fn.__name__,
                    description=" ".join(desc.split()),
                    parameters=schema_from_function(fn),
                    handler=fn,
                    timeout=timeout,
                )
            )
            return fn

        return decorator

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        # Sorted for a stable prompt prefix (keeps Ollama's KV cache valid).
        return [self._tools[n].schema() for n in sorted(self._tools)]

    def __len__(self) -> int:
        return len(self._tools)

    async def execute(self, call: ToolCall) -> ToolResult:
        started = time.perf_counter()
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult(
                ok=False,
                error=f"Unknown tool '{call.name}'. Available tools: {', '.join(self.names())}",
            )
        try:
            args = coerce_arguments(tool, call.arguments)
            data = await asyncio.wait_for(tool.handler(**args), timeout=tool.timeout or self.default_timeout)
            result = data if isinstance(data, ToolResult) else ToolResult(ok=True, data=data)
        except ToolError as exc:
            result = ToolResult(ok=False, error=str(exc))
        except asyncio.TimeoutError:
            result = ToolResult(ok=False, error=f"Tool '{call.name}' timed out")
        except Exception as exc:  # noqa: BLE001 - never let a tool crash the agent
            log.exception("Tool %s crashed", call.name)
            result = ToolResult(ok=False, error=f"Internal failure in '{call.name}': {exc.__class__.__name__}: {exc}")
        result.duration_ms = round((time.perf_counter() - started) * 1000, 1)
        return result


def load_tool_modules(registry: ToolRegistry, ctx: ToolContext, modules: list[str]) -> list[str]:
    """Import each module and call its ``register(registry, ctx)``.

    A broken optional module is logged and skipped; the assistant keeps running
    with the remaining tools. Returns the list of modules that failed.
    """
    failed: list[str] = []
    for module_name in modules:
        try:
            module = importlib.import_module(module_name)
            register = module.register
            register(registry, ctx)
        except Exception:  # noqa: BLE001
            log.exception("Failed to load tool module %s", module_name)
            failed.append(module_name)
    return failed
