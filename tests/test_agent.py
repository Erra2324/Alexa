from typing import Annotated

from conftest import ScriptedLLM

from scp_assistant.agent import Agent, CollectingSink
from scp_assistant.llm.base import LLMUnavailableError, TextDelta, ToolCall, ToolCallsEvent
from scp_assistant.tools.base import ToolRegistry


def make_agent(settings, personality, rounds):
    registry = ToolRegistry()
    executed = []

    @registry.tool(description="Control a light")
    async def control_light(target: Annotated[str, "target"], action: str) -> dict:
        executed.append((target, action))
        return {"accepted": True, "state": "on"}

    llm = ScriptedLLM(rounds)
    agent = Agent(llm=llm, registry=registry, personality=personality, settings=settings,
                  inventory_provider=lambda: "Registered zones: Kitchen.")
    return agent, llm, executed


async def test_tool_round_then_answer(settings, personality):
    agent, llm, executed = make_agent(settings, personality, [
        [ToolCallsEvent([ToolCall("control_light", {"target": "kitchen", "action": "turn_on"})])],
        [TextDelta("Status acknowledged. Illumination "), TextDelta("in the kitchen zone has been activated.")],
    ])
    sink = CollectingSink()
    result = await agent.handle("Turn on the kitchen lights", sink)

    assert executed == [("kitchen", "turn_on")]
    assert sink.sentences == ["Status acknowledged.", "Illumination in the kitchen zone has been activated."]
    assert result.error is None and result.tool_calls[0]["ok"]
    # Second request contains the tool result and the locked system prompt first.
    second = llm.requests[1]
    assert second[0].role == "system" and "AARC-7" in second[0].content
    assert [m.role for m in second[1:]] == ["user", "assistant", "tool"]
    # Reinforcement note is sent but never stored in history.
    assert "Protocol reminder" in second[1].content
    assert "Protocol reminder" not in agent.memory.messages()[0].content


async def test_raw_json_tool_call_is_executed_not_spoken(settings, personality):
    raw = '{"name": "control_light", "parameters": {"target": "hallway", "action": "turn_off"}}'
    agent, _, executed = make_agent(settings, personality, [
        [TextDelta(raw[:10]), TextDelta(raw[10:])],
        [TextDelta("Illumination in the hallway zone has been deactivated.")],
    ])
    sink = CollectingSink()
    await agent.handle("Hallway off", sink)
    assert executed == [("hallway", "turn_off")]
    assert all("{" not in s for s in sink.sentences)


async def test_think_block_is_not_spoken(settings, personality):
    agent, _, _ = make_agent(settings, personality, [
        [TextDelta("<thi"), TextDelta("nk>reasoning here</think>"), TextDelta("Query resolved.")],
    ])
    sink = CollectingSink()
    await agent.handle("Status?", sink)
    assert sink.sentences == ["Query resolved."]


async def test_llm_outage_answers_in_persona(settings, personality):
    agent, _, _ = make_agent(settings, personality, [LLMUnavailableError("connection refused")])
    sink = CollectingSink()
    result = await agent.handle("Hello", sink)
    assert "cognitive processing core is unavailable" in sink.text
    assert result.error and len(agent.memory) == 0  # failed turn not kept


async def test_duplicate_tool_calls_are_not_repeated(settings, personality):
    call = ToolCall("control_light", {"target": "kitchen", "action": "turn_on"})
    agent, _, executed = make_agent(settings, personality, [
        [ToolCallsEvent([call])],
        [ToolCallsEvent([ToolCall("control_light", dict(call.arguments))])],
        [TextDelta("Status acknowledged.")],
    ])
    await agent.handle("Kitchen on", CollectingSink())
    assert executed == [("kitchen", "turn_on")]


async def test_tool_round_limit(settings, personality):
    settings.llm.max_tool_rounds = 2
    rounds = [[ToolCallsEvent([ToolCall("control_light", {"target": f"t{i}", "action": "on"})])] for i in range(3)]
    agent, _, _ = make_agent(settings, personality, rounds)
    sink = CollectingSink()
    await agent.handle("loop", sink)
    assert "Procedural limit reached" in sink.text


async def test_memory_trims_whole_turns(settings, personality):
    settings.memory.max_turns = 2
    agent, _, _ = make_agent(settings, personality, [[TextDelta(f"Reply {i} recorded.")] for i in range(4)])
    for i in range(4):
        await agent.handle(f"message {i}", CollectingSink())
    roles = [m.role for m in agent.memory.messages()]
    assert roles == ["user", "assistant", "user", "assistant"]
    assert agent.memory.messages()[0].content == "message 2"
