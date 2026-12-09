"""Compact facility inventory that is embedded in the system prompt.

Giving the model the list of zones and controllable devices up front lets it
pick sensible targets without an extra ``list_entities`` round trip (each
round trip costs a full generation on a local model). Only stable data (names,
domains, areas) is included - never live states - so the system prompt stays
byte-identical between turns and Ollama's prompt cache remains valid.
"""

from __future__ import annotations

from collections import defaultdict

from .client import HomeAssistantClient

CONTROLLABLE = ["light", "switch", "input_boolean", "fan", "climate", "cover", "media_player",
                "scene", "script", "lock", "vacuum", "humidifier"]


def build_inventory_text(ha: HomeAssistantClient | None, max_entities: int = 80) -> str:
    if ha is None:
        return "Facility control network: not configured."
    entities = ha.entities(CONTROLLABLE)
    if not entities:
        return "Facility control network: no controllable devices registered at session start."

    sensors = len(ha.entities(["sensor", "binary_sensor"]))
    areas = ha.area_names()
    lines = [f"Registered zones: {', '.join(areas) if areas else 'none defined'}."]

    if len(entities) > max_entities:
        counts: dict[str, int] = defaultdict(int)
        for e in entities:
            counts[e.domain] += 1
        summary = ", ".join(f"{n} {d}" for d, n in sorted(counts.items()))
        lines.append(f"Controllable devices: {summary}. Use list_entities to look up specific devices.")
    else:
        by_area: dict[str, list[str]] = defaultdict(list)
        for e in entities:
            by_area[e.area or "Unassigned"].append(f"{e.name} [{e.domain}]")
        lines.append("Controllable devices by zone:")
        for area in sorted(by_area, key=lambda a: (a == "Unassigned", a)):
            lines.append(f"  {area}: {'; '.join(by_area[area])}")
    lines.append(f"Monitoring instruments (sensors): {sensors}. Query them with get_entity_state.")
    return "\n".join(lines)
