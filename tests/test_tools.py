import asyncio
from typing import Annotated, Literal, Optional

import pytest

from scp_assistant.llm.base import ToolCall
from scp_assistant.llm.tool_parsing import parse_tool_calls_from_text, tool_prefix_state
from scp_assistant.tools.base import ToolError, ToolRegistry, schema_from_function


async def sample(
    target: Annotated[str, "What to control"],
    action: Literal["turn_on", "turn_off"],
    brightness: Annotated[Optional[int], "0-100"] = None,
    enabled: bool = True,
) -> dict:
    return {"target": target, "action": action, "brightness": brightness, "enabled": enabled}


def test_schema_from_signature():
    schema = schema_from_function(sample)
    assert schema["required"] == ["target", "action"]
    assert schema["properties"]["target"] == {"type": "string", "description": "What to control"}
    assert schema["properties"]["action"] == {"type": "string", "enum": ["turn_on", "turn_off"]}
    assert schema["properties"]["brightness"] == {"type": "integer", "description": "0-100"}
    assert schema["properties"]["enabled"] == {"type": "boolean"}


@pytest.fixture
def registry() -> ToolRegistry:
    reg = ToolRegistry(default_timeout=0.5)
    reg.tool(description="Sample tool")(sample)

    @reg.tool(description="Fails on purpose")
    async def broken() -> None:
        raise ToolError("device offline")

    @reg.tool(description="Too slow")
    async def slow() -> None:
        await asyncio.sleep(5)

    return reg


async def test_execute_coerces_sloppy_arguments(registry):
    call = ToolCall("sample", {"target": "kitchen", "action": "Turn On", "brightness": "55.4",
                               "enabled": "false", "hallucinated": 1})
    result = await registry.execute(call)
    assert result.ok, result.error
    assert result.data == {"target": "kitchen", "action": "turn_on", "brightness": 55, "enabled": False}


async def test_execute_reports_errors_to_model(registry):
    missing = await registry.execute(ToolCall("sample", {"target": "x"}))
    assert not missing.ok and "action" in missing.error
    bad_enum = await registry.execute(ToolCall("sample", {"target": "x", "action": "explode"}))
    assert not bad_enum.ok and "must be one of" in bad_enum.error
    unknown = await registry.execute(ToolCall("nope", {}))
    assert not unknown.ok and "Unknown tool" in unknown.error
    broken = await registry.execute(ToolCall("broken", {}))
    assert broken.error == "device offline"
    slow = await registry.execute(ToolCall("slow", {}))
    assert "timed out" in slow.error


def test_disabled_tools_are_not_registered():
    reg = ToolRegistry(disabled=["sample"])
    reg.tool()(sample)
    assert reg.names() == []


@pytest.mark.parametrize(
    "text",
    [
        '<tool_call>{"name": "sample", "arguments": {"target": "x", "action": "turn_on"}}</tool_call>',
        '{"name": "sample", "parameters": {"target": "x", "action": "turn_on"}}',
        '<|python_tag|>{"name": "sample", "parameters": {"target": "x", "action": "turn_on"}}',
        '[TOOL_CALLS] [{"name": "sample", "arguments": {"target": "x", "action": "turn_on"}}]',
        '```json\n{"name": "sample", "arguments": "{\\"target\\": \\"x\\", \\"action\\": \\"turn_on\\"}"}\n```',
    ],
)
def test_parse_raw_tool_calls(text):
    calls = parse_tool_calls_from_text(text, ["sample"])
    assert len(calls) == 1
    assert calls[0].name == "sample"
    assert calls[0].arguments == {"target": "x", "action": "turn_on"}


def test_parse_ignores_unknown_tools_and_prose():
    assert parse_tool_calls_from_text('{"name": "rm_rf", "arguments": {}}', ["sample"]) == []
    assert parse_tool_calls_from_text("Status acknowledged.", ["sample"]) == []


def test_tool_prefix_state():
    assert tool_prefix_state("  {") == "tool"
    assert tool_prefix_state("<tool") == "undecided"
    assert tool_prefix_state("<tool_call>") == "tool"
    assert tool_prefix_state("Status") == "prose"
    assert tool_prefix_state("[Notice] door") == "prose"
