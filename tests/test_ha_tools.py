"""Home Assistant tools against a mocked HA REST API, plus announcements and timers."""

import asyncio
import json

import httpx
import pytest

from scp_assistant.announcements import AnnouncementHub, HAStateAnnouncer
from scp_assistant.config import AnnouncementRule, AnnouncementsConfig
from scp_assistant.homeassistant.client import HomeAssistantClient
from scp_assistant.llm.base import ToolCall
from scp_assistant.tools import homeassistant_tools, system_tools
from scp_assistant.tools.base import ToolContext, ToolRegistry

STATES = [
    {"entity_id": "light.kitchen_ceiling", "state": "off", "attributes": {"friendly_name": "Kitchen Ceiling"}},
    {"entity_id": "light.kitchen_counter", "state": "off", "attributes": {"friendly_name": "Kitchen Counter"}},
    {"entity_id": "sensor.living_temp", "state": "21.4",
     "attributes": {"friendly_name": "Living Room Temperature", "unit_of_measurement": "°C"}},
    {"entity_id": "lock.front_door", "state": "locked", "attributes": {"friendly_name": "Front Door"}},
    {"entity_id": "climate.hall", "state": "heat",
     "attributes": {"friendly_name": "Hall Thermostat", "min_temp": 7, "max_temp": 30}},
]
AREAS = "light.kitchen_ceiling\tKitchen\nlight.kitchen_counter\tKitchen\nsensor.living_temp\tLiving Room\n"


@pytest.fixture
async def ha_setup(settings):
    service_calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/states":
            return httpx.Response(200, json=STATES)
        if path == "/api/template":
            return httpx.Response(200, text=AREAS, headers={"content-type": "text/plain"})
        if path.startswith("/api/services/"):
            service_calls.append((path, json.loads(request.content)))
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    settings.homeassistant.websocket = False
    ha = HomeAssistantClient(settings.homeassistant, transport=httpx.MockTransport(handler))
    await ha.start()
    registry = ToolRegistry()
    homeassistant_tools.register(registry, ToolContext(settings=settings, data_dir=settings.assistant.data_dir, ha=ha))
    yield registry, ha, service_calls
    await ha.close()


async def test_light_by_zone_calls_service_for_all_matches(ha_setup):
    registry, _, calls = ha_setup
    result = await registry.execute(ToolCall("control_light", {"target": "kitchen", "action": "turn_on",
                                                               "brightness_pct": "40"}))
    assert result.ok, result.error
    path, body = calls[-1]
    assert path == "/api/services/light/turn_on"
    assert body == {"entity_id": ["light.kitchen_ceiling", "light.kitchen_counter"], "brightness_pct": 40}


async def test_sensor_state_and_lock_policy(ha_setup):
    registry, _, calls = ha_setup
    state = await registry.execute(ToolCall("get_entity_state", {"target": "living room temperature"}))
    assert state.data["entities"][0]["state"] == "21.4"
    unlock = await registry.execute(ToolCall("control_lock", {"target": "front door", "action": "unlock"}))
    assert not unlock.ok and "allow_unlock" in unlock.error
    assert calls == []  # nothing was sent to HA


async def test_climate_range_is_validated(ha_setup):
    registry, _, calls = ha_setup
    too_hot = await registry.execute(ToolCall("set_climate", {"target": "hall", "temperature": 45}))
    assert not too_hot.ok and "outside the permitted range" in too_hot.error
    ok = await registry.execute(ToolCall("set_climate", {"target": "hall", "temperature": 21.5}))
    assert ok.ok and calls[-1] == ("/api/services/climate/set_temperature",
                                   {"entity_id": ["climate.hall"], "temperature": 21.5})


async def test_offline_home_assistant_is_reported(ha_setup):
    registry, ha, _ = ha_setup

    def down(request):
        raise httpx.ConnectError("refused")

    ha._http._transport = httpx.MockTransport(down)
    result = await registry.execute(ToolCall("control_light", {"target": "kitchen", "action": "turn_off"}))
    assert not result.ok and "NOT executed" in result.error


async def test_announcement_rule_fires_once_per_cooldown(ha_setup):
    _, ha, _ = ha_setup
    hub = AnnouncementHub()
    cfg = AnnouncementsConfig(enabled=True, rules=[AnnouncementRule.model_validate(
        {"entity_id": "lock.*", "to": "unlocked", "message": "Notice: access point {name} in {area} is {state}."})])
    announcer = HAStateAnnouncer(cfg, hub, ha)
    old, new = {"state": "locked"}, {"state": "unlocked"}
    announcer._on_state_changed("lock.front_door", old, new)
    announcer._on_state_changed("lock.front_door", old, new)  # within cooldown
    announcer._on_state_changed("lock.front_door", new, new)  # attribute-only change
    assert hub.queue.qsize() == 1
    assert await hub.get() == "Notice: access point Front Door in unassigned zone is unlocked."


async def test_timer_announces(settings, personality):
    announced = []
    registry = ToolRegistry()
    system_tools.register(registry, ToolContext(settings=settings, data_dir=settings.assistant.data_dir,
                                                personality=personality, announce=announced.append))
    result = await registry.execute(ToolCall("set_timer", {"duration_seconds": 1, "label": "Tea"}))
    assert result.ok
    listed = await registry.execute(ToolCall("list_timers", {}))
    assert listed.data["timers"][0]["label"] == "tea"
    await asyncio.sleep(1.2)
    assert announced == ["Notice: the interval designated tea has elapsed."]
