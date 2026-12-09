"""Home Assistant tools: lights, switches, climate, covers, media, scenes, locks, sensors...

Every tool takes a free-form ``target`` ("kitchen", "bedroom lamp",
"light.desk") that is resolved by :mod:`scp_assistant.homeassistant.resolver`.
Tool descriptions are short on purpose: all schemas are sent with every
request, and each extra token costs prompt-processing time on a local model.

(No ``from __future__ import annotations`` here: the tool schemas are built
from runtime type hints of functions defined inside ``register``.)
"""

import asyncio
import logging
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Literal, Optional

from ..homeassistant.client import EntityInfo, HomeAssistantError, HomeAssistantUnavailable
from ..homeassistant.resolver import resolve_target
from .base import ToolContext, ToolError, ToolRegistry

log = logging.getLogger(__name__)

OFFLINE = (
    "Home Assistant is unreachable. The command was NOT executed. "
    "Report that the facility control network is offline."
)

Target = Annotated[str, "Device, group or zone in plain words, e.g. 'kitchen', 'desk lamp', 'all', or an entity_id"]
DomainName = Literal[
    "light", "switch", "input_boolean", "fan", "climate", "cover", "media_player", "scene",
    "script", "sensor", "binary_sensor", "weather", "calendar", "lock", "vacuum", "humidifier",
]


def _ago(iso: str | None) -> str | None:
    if not iso:
        return None
    try:
        then = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return None
    seconds = int((datetime.now(timezone.utc) - then).total_seconds())
    if seconds < 90:
        return f"{seconds} seconds ago"
    if seconds < 5400:
        return f"{seconds // 60} minutes ago"
    if seconds < 172800:
        return f"{seconds // 3600} hours ago"
    return f"{seconds // 86400} days ago"


def describe(entity: EntityInfo, raw_state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Model-friendly summary of an entity: only attributes worth speaking about."""
    out = entity.brief()
    a = entity.attributes
    if entity.domain == "light" and entity.state == "on":
        if isinstance(a.get("brightness"), (int, float)):
            out["brightness_pct"] = round(a["brightness"] / 255 * 100)
        if a.get("color_temp_kelvin"):
            out["color_temp_kelvin"] = a["color_temp_kelvin"]
    elif entity.domain == "climate":
        for key in ("current_temperature", "temperature", "target_temp_low", "target_temp_high",
                    "hvac_action", "current_humidity", "preset_mode"):
            if a.get(key) is not None:
                out[key] = a[key]
    elif entity.domain == "cover" and a.get("current_position") is not None:
        out["position_pct"] = a["current_position"]
    elif entity.domain == "media_player":
        for key in ("media_title", "media_artist", "source"):
            if a.get(key):
                out[key] = a[key]
        if isinstance(a.get("volume_level"), (int, float)):
            out["volume_pct"] = round(a["volume_level"] * 100)
    elif entity.domain == "fan" and a.get("percentage") is not None:
        out["speed_pct"] = a["percentage"]
    if a.get("device_class"):
        out["device_class"] = a["device_class"]
    if a.get("battery_level") is not None:
        out["battery_pct"] = a["battery_level"]
    if raw_state and raw_state.get("last_changed"):
        out["last_changed"] = _ago(raw_state["last_changed"])
    return out


def register(registry: ToolRegistry, ctx: ToolContext) -> None:
    ha = ctx.ha
    if ha is None:
        log.info("Home Assistant disabled or not configured; HA tools not registered")
        return
    cfg = ctx.settings.homeassistant

    # ------------------------------------------------------------ helpers
    def resolve(target: str, domains: list[str], limit: int = 50) -> list[EntityInfo]:
        candidates = ha.entities(domains)
        if not candidates:
            if not ha.available:
                raise ToolError(OFFLINE)
            raise ToolError(f"No {'/'.join(domains)} devices are registered in Home Assistant.")
        result = resolve_target(target, candidates, ha.area_names())
        if result.ambiguous:
            options = "; ".join(f"{e.name}" + (f" ({e.area})" if e.area else "") for e in result.candidates)
            raise ToolError(f"Ambiguous target '{target}'. Ask the operator to choose one of: {options}")
        if not result.ok:
            pool = result.candidates or candidates[:15]
            options = "; ".join(e.name + (f" ({e.area})" if e.area else "") for e in pool)
            raise ToolError(f"No {'/'.join(domains)} device matches '{target}'. Known devices: {options}")
        if len(result.entities) > limit:
            raise ToolError(f"Target '{target}' matches {len(result.entities)} devices; be more specific.")
        return result.entities

    async def run_service(service: str, entities: list[EntityInfo], **data: Any) -> dict[str, Any]:
        """Call ``<domain>.<service>`` for each domain present and report new states."""
        payload_extra = {k: v for k, v in data.items() if v is not None}
        groups: dict[str, list[str]] = defaultdict(list)
        for e in entities:
            groups[e.domain].append(e.entity_id)
        try:
            for domain, ids in groups.items():
                await ha.call_service(domain, service, {"entity_id": ids, **payload_extra})
        except HomeAssistantUnavailable:
            raise ToolError(OFFLINE) from None
        except HomeAssistantError as exc:
            raise ToolError(f"Home Assistant rejected the command: {exc}") from None

        # Give state_changed events a moment to arrive so the reported state is fresh.
        await asyncio.sleep(0.4 if cfg.websocket else 0.0)
        states = [describe(ha.entity(e.entity_id) or e) for e in entities]
        result: dict[str, Any] = {"command": service, "accepted": True, "targets": states[:10]}
        if len(states) > 10:
            result["additional_targets"] = len(states) - 10
        return result

    # -------------------------------------------------------------- queries
    @registry.tool(description="List devices/sensors with their current state, optionally filtered by domain and/or zone.")
    async def list_entities(
        domain: Optional[DomainName] = None,
        area: Annotated[Optional[str], "Zone/room name, e.g. 'kitchen'"] = None,
    ) -> dict[str, Any]:
        entities = ha.entities([domain] if domain else None)
        if area:
            wanted = area.strip().lower()
            entities = [e for e in entities if e.area and (wanted in e.area.lower() or e.area.lower() in wanted)]
        if not entities and not ha.available:
            raise ToolError(OFFLINE)
        return {
            "count": len(entities),
            "entities": [e.brief() for e in entities[:60]],
            "truncated": len(entities) > 60,
        }

    @registry.tool(description="Read the current state of a device or sensor (temperature, humidity, door, motion, power...).")
    async def get_entity_state(target: Target) -> dict[str, Any]:
        entities = resolve(target, list(cfg.allowed_domains), limit=12)
        if not ha.available:
            try:
                await ha.refresh_states()
            except HomeAssistantError:
                pass
        stale = not ha.available
        out = {"entities": [describe(e, ha.raw_state(e.entity_id)) for e in entities]}
        if stale:
            out["warning"] = "Home Assistant is offline; values are the last known readings and may be outdated."
        return out

    # -------------------------------------------------------------- control
    @registry.tool(description="Control lights: turn on/off/toggle, set brightness, colour or colour temperature.")
    async def control_light(
        target: Target,
        action: Literal["turn_on", "turn_off", "toggle"],
        brightness_pct: Annotated[Optional[int], "0-100"] = None,
        color_name: Annotated[Optional[str], "Colour name, e.g. 'red', 'blue', 'orange'"] = None,
        color_temp_kelvin: Annotated[Optional[int], "2000 (warm) - 6500 (cold)"] = None,
    ) -> dict[str, Any]:
        entities = resolve(target, ["light"])
        has_params = brightness_pct is not None or bool(color_name) or bool(color_temp_kelvin)
        if action == "turn_off" or (brightness_pct is not None and brightness_pct <= 0):
            return await run_service("turn_off", entities)
        if action == "toggle" and not has_params:
            return await run_service("toggle", entities)
        return await run_service(
            "turn_on",
            entities,
            brightness_pct=max(1, min(100, brightness_pct)) if brightness_pct is not None else None,
            color_name=color_name.lower().replace(" ", "") if color_name else None,
            color_temp_kelvin=max(1500, min(9000, color_temp_kelvin)) if color_temp_kelvin else None,
        )

    @registry.tool(description="Turn switches, smart plugs, input booleans, fans or humidifiers on/off/toggle.")
    async def control_switch(
        target: Target,
        action: Literal["turn_on", "turn_off", "toggle"],
        fan_speed_pct: Annotated[Optional[int], "Fans only, 0-100"] = None,
    ) -> dict[str, Any]:
        entities = resolve(target, ["switch", "input_boolean", "fan", "humidifier"])
        if fan_speed_pct is not None and all(e.domain == "fan" for e in entities):
            return await run_service("set_percentage", entities, percentage=max(0, min(100, fan_speed_pct)))
        return await run_service(action, entities)

    @registry.tool(description="Environmental control: set target temperature and/or HVAC mode of a thermostat.")
    async def set_climate(
        target: Target,
        temperature: Annotated[Optional[float], "Target temperature in the system's unit"] = None,
        hvac_mode: Optional[Literal["off", "heat", "cool", "heat_cool", "auto", "dry", "fan_only"]] = None,
    ) -> dict[str, Any]:
        if temperature is None and hvac_mode is None:
            raise ToolError("Provide a temperature and/or an hvac_mode.")
        entities = resolve(target, ["climate"], limit=10)
        if temperature is not None:
            for e in entities:
                lo, hi = e.attributes.get("min_temp"), e.attributes.get("max_temp")
                if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and not lo <= temperature <= hi:
                    raise ToolError(f"{temperature} is outside the permitted range {lo}-{hi} for {e.name}.")
            return await run_service("set_temperature", entities, temperature=temperature, hvac_mode=hvac_mode)
        return await run_service("set_hvac_mode", entities, hvac_mode=hvac_mode)

    @registry.tool(description="Blinds, shades, curtains, garage doors: open, close, stop or set position.")
    async def control_cover(
        target: Target,
        action: Literal["open", "close", "stop", "set_position"],
        position_pct: Annotated[Optional[int], "0 (closed) - 100 (open), for set_position"] = None,
    ) -> dict[str, Any]:
        entities = resolve(target, ["cover"])
        if action == "set_position":
            if position_pct is None:
                raise ToolError("position_pct is required for set_position.")
            return await run_service("set_cover_position", entities, position=max(0, min(100, position_pct)))
        return await run_service(f"{action}_cover", entities)

    @registry.tool(description="Media players/speakers/TVs: play, pause, stop, next, previous, volume, mute, power.")
    async def control_media(
        target: Target,
        action: Literal["play", "pause", "stop", "next", "previous", "set_volume", "mute", "unmute",
                        "turn_on", "turn_off"],
        volume_pct: Annotated[Optional[int], "0-100, for set_volume"] = None,
    ) -> dict[str, Any]:
        entities = resolve(target, ["media_player"], limit=10)
        services = {"play": "media_play", "pause": "media_pause", "stop": "media_stop",
                    "next": "media_next_track", "previous": "media_previous_track",
                    "turn_on": "turn_on", "turn_off": "turn_off"}
        if action == "set_volume":
            if volume_pct is None:
                raise ToolError("volume_pct is required for set_volume.")
            return await run_service("volume_set", entities, volume_level=max(0, min(100, volume_pct)) / 100)
        if action in ("mute", "unmute"):
            return await run_service("volume_mute", entities, is_volume_muted=action == "mute")
        return await run_service(services[action], entities)

    @registry.tool(description="Activate a scene or run a script (routines such as 'movie night' or 'good night').")
    async def run_scene_or_script(target: Target) -> dict[str, Any]:
        entities = resolve(target, ["scene", "script"], limit=1)
        return await run_service("turn_on", entities)

    @registry.tool(description="Access points: lock or unlock a door lock.")
    async def control_lock(target: Target, action: Literal["lock", "unlock"]) -> dict[str, Any]:
        entities = resolve(target, ["lock"], limit=5)
        if action == "unlock" and not cfg.allow_unlock:
            raise ToolError(
                "Unlock operations are disabled by security policy (allow_unlock: false). "
                "Inform the operator that elevated clearance is required."
            )
        return await run_service(action, entities)

    @registry.tool(description="Robot vacuum: start, pause, stop or return to dock.")
    async def control_vacuum(target: Target, action: Literal["start", "pause", "stop", "return_to_base"]) -> dict[str, Any]:
        entities = resolve(target, ["vacuum"], limit=3)
        return await run_service(action, entities)

    # ------------------------------------------------------ weather / calendar
    @registry.tool(description="Current weather conditions and a short forecast from Home Assistant.")
    async def get_weather(
        target: Annotated[Optional[str], "Weather entity; omit for the default"] = None,
        include_forecast: bool = True,
    ) -> dict[str, Any]:
        entities = resolve(target, ["weather"], limit=1) if target else ha.entities(["weather"])[:1]
        if not entities:
            raise ToolError(OFFLINE if not ha.available else "No weather entity is configured in Home Assistant.")
        w = entities[0]
        a = w.attributes
        out: dict[str, Any] = {"condition": w.state}
        for key in ("temperature", "temperature_unit", "humidity", "wind_speed", "wind_speed_unit",
                    "pressure", "pressure_unit", "apparent_temperature"):
            if a.get(key) is not None:
                out[key] = a[key]
        if include_forecast:
            try:
                resp = await ha.call_service(
                    "weather", "get_forecasts", {"entity_id": w.entity_id, "type": "daily"}, return_response=True
                )
                forecast = ((resp or {}).get("service_response") or {}).get(w.entity_id, {}).get("forecast", [])
                out["forecast"] = [
                    {k: day.get(k) for k in ("datetime", "condition", "temperature", "templow",
                                             "precipitation_probability") if day.get(k) is not None}
                    for day in forecast[:3]
                ]
            except HomeAssistantError as exc:
                log.debug("Forecast unavailable: %s", exc)
        return out

    @registry.tool(description="Upcoming calendar events from Home Assistant calendars.")
    async def get_calendar_events(
        days_ahead: Annotated[int, "How many days ahead to look (1 = today/next 24h)"] = 1,
        calendar: Annotated[Optional[str], "Calendar name; omit for all"] = None,
    ) -> dict[str, Any]:
        calendars = resolve(calendar, ["calendar"], limit=10) if calendar else ha.entities(["calendar"])
        if not calendars:
            raise ToolError(OFFLINE if not ha.available else "No calendars are configured in Home Assistant.")
        now = datetime.now(timezone.utc)
        end = now + timedelta(days=max(1, min(days_ahead, 31)))
        events: list[dict[str, Any]] = []
        try:
            for cal in calendars:
                for ev in await ha.get_calendar_events(cal.entity_id, now.isoformat(), end.isoformat()):
                    start = ev.get("start", {})
                    events.append({
                        "calendar": cal.name,
                        "summary": ev.get("summary"),
                        "start": start.get("dateTime") or start.get("date"),
                        "location": ev.get("location") or None,
                    })
        except HomeAssistantUnavailable:
            raise ToolError(OFFLINE) from None
        events.sort(key=lambda e: e["start"] or "")
        return {"count": len(events), "events": events[:15]}

    # ------------------------------------------------------- generic (opt-in)
    if cfg.enable_generic_service_tool:
        @registry.tool(description="Advanced: call any Home Assistant service. Use only if no specific tool fits.")
        async def call_ha_service(
            domain: str,
            service: str,
            target: Annotated[Optional[str], "Device or zone in plain words"] = None,
            data: Annotated[Optional[dict], "Extra service data"] = None,
        ) -> dict[str, Any]:
            if domain not in cfg.allowed_domains:
                raise ToolError(f"Domain '{domain}' is not permitted. Allowed: {', '.join(cfg.allowed_domains)}")
            entities = resolve(target, [domain]) if target else []
            if entities:
                return await run_service(service, entities, **(data or {}))
            try:
                await ha.call_service(domain, service, data or {})
            except HomeAssistantUnavailable:
                raise ToolError(OFFLINE) from None
            except HomeAssistantError as exc:
                raise ToolError(str(exc)) from None
            return {"command": f"{domain}.{service}", "accepted": True}
