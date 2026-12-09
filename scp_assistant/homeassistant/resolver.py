"""Resolve natural-language targets ("kitchen lights") to Home Assistant entities.

Local 8-14B models are good at intent but bad at guessing exact entity IDs.
Instead of making the model call ``list_entities`` before every command, tools
accept a free-form ``target`` and resolve it here:

1. exact entity_id              ``light.kitchen_ceiling``
2. "all" / "everything"         every entity of the tool's domains
3. exact friendly name          ``Kitchen Ceiling``
4. area (+ optional qualifier)  ``kitchen`` -> all kitchen lights,
                                ``kitchen ceiling`` -> ceiling light in kitchen
5. fuzzy name match             ``ceiling lamp`` -> ``Kitchen Ceiling``
6. comma / "and" lists          ``kitchen and hallway``

Ambiguous matches are reported back so the model asks a clarifying question
rather than switching the wrong device.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .client import EntityInfo

# Words that describe the *kind* of device; ignored when matching names.
DOMAIN_WORDS = {
    "light", "lights", "lamp", "lamps", "lighting", "illumination", "bulb", "bulbs",
    "switch", "switches", "plug", "plugs", "outlet", "socket", "sockets",
    "thermostat", "heating", "heater", "climate", "ac", "hvac", "environmental", "control",
    "blind", "blinds", "shade", "shades", "curtain", "curtains", "cover", "covers", "shutter", "shutters",
    "speaker", "speakers", "player", "media", "tv", "television",
    "fan", "fans", "sensor", "sensors", "scene", "scenes", "script", "scripts",
    "lock", "locks", "door", "access", "point", "system", "systems", "device", "devices",
    # German equivalents (for the German personality profile)
    "licht", "lichter", "lampe", "lampen", "beleuchtung", "schalter", "steckdose",
    "heizung", "rollo", "rollos", "jalousie", "rollladen",
}
STOP_WORDS = {
    "the", "a", "an", "in", "on", "of", "at", "my", "our", "zone", "sector", "room",
    "please", "to", "for", "der", "die", "das", "im", "den", "dem", "bitte",
}
ALL_WORDS = {"all", "every", "everything", "entire", "whole", "alle", "alles", "gesamte"}

_SPLIT_RE = re.compile(r"\s*(?:,|\band\b|\bund\b|&)\s*", re.IGNORECASE)


def _tokens(text: str) -> list[str]:
    text = text.lower().replace("_", " ").replace(".", " ")
    return re.findall(r"[a-z0-9äöüß]+", text)


def _core(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in STOP_WORDS and t not in DOMAIN_WORDS]


@dataclass
class Resolution:
    entities: list[EntityInfo] = field(default_factory=list)
    matched_by: str = "none"
    ambiguous: bool = False
    candidates: list[EntityInfo] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.entities) and not self.ambiguous


def _name_score(query_core: list[str], entity: EntityInfo) -> float:
    name_tokens = _core(_tokens(entity.name)) or _tokens(entity.name)
    id_tokens = _core(_tokens(entity.entity_id.split(".", 1)[-1]))
    area_tokens = _core(_tokens(entity.area or ""))
    pool = set(name_tokens) | set(id_tokens) | set(area_tokens)
    if not query_core:
        return 0.0
    overlap = sum(1 for t in query_core if t in pool) / len(query_core)
    q = " ".join(query_core)
    ratio = max(
        SequenceMatcher(None, q, " ".join(name_tokens)).ratio(),
        SequenceMatcher(None, q, " ".join(area_tokens + name_tokens)).ratio(),
    )
    return 0.65 * overlap + 0.35 * ratio


def _resolve_single(query: str, entities: list[EntityInfo], areas: list[str]) -> Resolution:
    q = query.strip()
    if not q:
        return Resolution()

    by_id = {e.entity_id.lower(): e for e in entities}
    if q.lower() in by_id:
        return Resolution([by_id[q.lower()]], "entity_id")

    tokens = _tokens(q)
    core = _core(tokens)

    if any(t in ALL_WORDS for t in tokens) and not [t for t in core if t not in ALL_WORDS]:
        return Resolution(list(entities), "all")
    core = [t for t in core if t not in ALL_WORDS]

    # Exact friendly-name match (ignoring case/punctuation).
    q_norm = " ".join(tokens)
    exact = [e for e in entities if " ".join(_tokens(e.name)) == q_norm]
    if exact:
        return Resolution(exact, "name")

    # Area match: the longest area whose core tokens all appear in the query.
    best_area, best_len = None, 0
    for area in areas:
        area_core = _core(_tokens(area)) or _tokens(area)
        if area_core and all(t in core for t in area_core) and len(area_core) > best_len:
            best_area, best_len = area, len(area_core)
    if best_area:
        area_core = _core(_tokens(best_area)) or _tokens(best_area)
        remainder = [t for t in core if t not in area_core]
        in_area = [e for e in entities if e.area == best_area]
        if in_area and not remainder:
            return Resolution(in_area, "area")
        if in_area and remainder:
            scored = sorted(((_name_score(remainder, e), e) for e in in_area), key=lambda x: -x[0])
            if scored and scored[0][0] >= 0.5:
                top = scored[0][0]
                winners = [e for s, e in scored if s >= top - 0.02]
                return Resolution(winners, "area+name")

    if not core:
        return Resolution()

    scored = sorted(((_name_score(core, e), e) for e in entities), key=lambda x: -x[0])
    if not scored or scored[0][0] < 0.5:
        return Resolution(candidates=[e for s, e in scored[:8] if s > 0.2], matched_by="none")
    top_score, top = scored[0]
    close = [e for s, e in scored[1:] if s >= top_score - 0.04]
    if close:
        same_name = all(_tokens(e.name) == _tokens(top.name) for e in close)
        if same_name:  # e.g. a light group and its member share a name
            return Resolution([top, *close], "fuzzy")
        return Resolution([], "fuzzy", ambiguous=True, candidates=[top, *close][:8])
    return Resolution([top], "fuzzy")


def resolve_target(query: str, entities: list[EntityInfo], areas: list[str]) -> Resolution:
    """Resolve ``query`` against ``entities`` (already filtered to the right domains)."""
    single = _resolve_single(query, entities, areas)
    if single.ok or single.ambiguous:
        return single

    parts = [p for p in _SPLIT_RE.split(query) if p.strip()]
    if len(parts) > 1:
        found: dict[str, EntityInfo] = {}
        for part in parts:
            sub = _resolve_single(part, entities, areas)
            if sub.ambiguous:
                return sub
            if not sub.ok:
                return Resolution(candidates=sub.candidates)
            for e in sub.entities:
                found[e.entity_id] = e
        return Resolution(list(found.values()), "list")
    return single
