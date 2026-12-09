"""Shared fixtures: settings, a scripted fake LLM, and fake Home Assistant entities."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, AsyncIterator

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scp_assistant.config import Settings  # noqa: E402
from scp_assistant.homeassistant.client import EntityInfo  # noqa: E402
from scp_assistant.llm.base import (  # noqa: E402
    LLMBackend,
    Message,
    StreamDone,
    StreamEvent,
)
from scp_assistant.personality import load_personality  # noqa: E402


class ScriptedLLM(LLMBackend):
    """Replays a list of rounds; each round is a list of stream events (or an exception)."""

    name = "scripted"
    model = "fake"

    def __init__(self, rounds: list[Any]) -> None:
        self.rounds = list(rounds)
        self.requests: list[list[Message]] = []

    async def stream_chat(self, messages, tools=None) -> AsyncIterator[StreamEvent]:  # type: ignore[override]
        self.requests.append(list(messages))
        if not self.rounds:
            yield StreamDone({})
            return
        events = self.rounds.pop(0)
        if isinstance(events, Exception):
            raise events
        for event in events:
            if isinstance(event, Exception):
                raise event
            yield event
        yield StreamDone({})

    async def health(self) -> dict[str, Any]:
        return {"ok": True, "detail": "scripted"}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = Settings()
    s.assistant.data_dir = str(tmp_path / "data")
    s.logging.directory = str(tmp_path / "logs")
    return s


@pytest.fixture
def personality():
    p = load_personality(ROOT / "config" / "personality", "scp_archival")
    p.bind(designation="AARC-7", site_name="Site-R1", operator_title="Researcher", language="English")
    return p


def make_entity(entity_id: str, name: str, area: str | None, state: str = "off", **attrs: Any) -> EntityInfo:
    return EntityInfo(
        entity_id=entity_id,
        name=name,
        domain=entity_id.split(".")[0],
        area=area,
        state=state,
        attributes={"friendly_name": name, **attrs},
    )


@pytest.fixture
def entities() -> list[EntityInfo]:
    return [
        make_entity("light.kitchen_ceiling", "Kitchen Ceiling", "Kitchen"),
        make_entity("light.kitchen_counter", "Kitchen Counter", "Kitchen"),
        make_entity("light.living_room_lamp", "Reading Lamp", "Living Room"),
        make_entity("light.hallway", "Hallway", "Hallway"),
        make_entity("light.bedroom_ceiling", "Bedroom Ceiling", "Bedroom"),
    ]
