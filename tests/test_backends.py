"""Wire-format tests for the LLM backends and the Home Assistant client (no network)."""

import json

import httpx
import pytest

from scp_assistant.config import HomeAssistantConfig
from scp_assistant.homeassistant.client import HomeAssistantClient, HomeAssistantUnavailable
from scp_assistant.llm.base import LLMModelNotFoundError, Message, TextDelta, ToolCall, ToolCallsEvent
from scp_assistant.llm.ollama import OllamaBackend
from scp_assistant.llm.openai_compat import OpenAICompatBackend


async def collect(backend, messages=None):
    return [e async for e in backend.stream_chat(messages or [Message("user", "hi")], tools=[])]


async def test_ollama_stream_with_tool_call():
    lines = [
        {"message": {"role": "assistant", "content": "Status "}, "done": False},
        {"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "control_light", "arguments": {"target": "kitchen"}}}]}, "done": False},
        {"message": {"role": "assistant", "content": ""}, "done": True, "eval_count": 10, "eval_duration": 5e8},
    ]
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, text="\n".join(json.dumps(line) for line in lines))

    backend = OllamaBackend("qwen2.5:14b", transport=httpx.MockTransport(handler), num_ctx=8192)
    history = [
        Message("user", "kitchen on"),
        Message("assistant", "", tool_calls=[ToolCall("control_light", {"target": "kitchen"}, id="c1")]),
        Message("tool", '{"status": "ok"}', tool_call_id="c1", name="control_light"),
    ]
    events = await collect(backend, history)
    assert isinstance(events[0], TextDelta) and events[0].text == "Status "
    calls = next(e for e in events if isinstance(e, ToolCallsEvent)).calls
    assert calls[0].name == "control_light" and calls[0].arguments == {"target": "kitchen"}
    assert events[-1].metrics["tokens_per_s"] == 20.0
    payload = seen["payload"]
    assert payload["options"]["num_ctx"] == 8192 and payload["stream"] is True
    assert payload["messages"][2] == {"role": "tool", "content": '{"status": "ok"}', "tool_name": "control_light"}
    assert "think" not in payload


async def test_ollama_missing_model_maps_to_clear_error():
    backend = OllamaBackend("nope:1b", transport=httpx.MockTransport(
        lambda r: httpx.Response(404, json={"error": "model 'nope:1b' not found"})))
    with pytest.raises(LLMModelNotFoundError, match="ollama pull nope:1b"):
        await collect(backend)


async def test_openai_compat_reassembles_fragmented_tool_calls():
    chunks = [
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "x1", "function": {"name": "control_light",
                                                                                     "arguments": '{"tar'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'get": "hall"}'}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    backend = OpenAICompatBackend("mlx-model", transport=httpx.MockTransport(lambda r: httpx.Response(200, text=body)))
    events = await collect(backend)
    calls = next(e for e in events if isinstance(e, ToolCallsEvent)).calls
    assert calls[0].id == "x1" and calls[0].arguments == {"target": "hall"}


def ha_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/api/states":
        return httpx.Response(200, json=[
            {"entity_id": "light.kitchen", "state": "off", "attributes": {"friendly_name": "Kitchen"}},
            {"entity_id": "sensor.temp", "state": "21.5", "attributes": {"unit_of_measurement": "°C"}},
            {"entity_id": "automation.x", "state": "on", "attributes": {}},
        ])
    if request.url.path == "/api/services/light/turn_on":
        assert json.loads(request.content) == {"entity_id": ["light.kitchen"]}
        return httpx.Response(200, json=[
            {"entity_id": "light.kitchen", "state": "on", "attributes": {"friendly_name": "Kitchen"}}])
    if request.url.path == "/api/template":
        return httpx.Response(200, text="light.kitchen\tKitchen\nsensor.temp\t\n",
                              headers={"content-type": "text/plain"})
    return httpx.Response(404)


async def test_ha_client_states_services_and_areas():
    cfg = HomeAssistantConfig(url="http://ha.test:8123", token="t", websocket=False)
    ha = HomeAssistantClient(cfg, transport=httpx.MockTransport(ha_handler))
    await ha.start()
    assert ha.available
    assert [e.entity_id for e in ha.entities()] == ["light.kitchen", "sensor.temp"]  # automation not allowed
    assert ha.entity("light.kitchen").area == "Kitchen"
    await ha.call_service("light", "turn_on", {"entity_id": ["light.kitchen"]})
    assert ha.entity("light.kitchen").state == "on"
    await ha.close()


async def test_ha_circuit_breaker_fails_fast():
    calls = {"n": 0}

    def down(request):
        calls["n"] += 1
        raise httpx.ConnectError("refused")

    cfg = HomeAssistantConfig(url="http://ha.test:8123", token="t", websocket=False, retry_after_seconds=30)
    ha = HomeAssistantClient(cfg, transport=httpx.MockTransport(down))
    await ha.start()  # must not raise
    with pytest.raises(HomeAssistantUnavailable):
        await ha.call_service("light", "turn_on", {})
    assert calls["n"] == 1  # second call short-circuited without touching the network
    await ha.close()
