"""Proactive announcements: timers and Home Assistant state-change rules.

Producers (timer tool, HA WebSocket listener) push text into the
:class:`AnnouncementHub`; the active interface consumes it and prints or
speaks it when no conversation turn is in progress.

Example rule (config.yaml)::

    announcements:
      enabled: true
      rules:
        - entity_id: binary_sensor.front_door
          to: "on"
          message: "Notice: access point {name} has been opened."
"""

from __future__ import annotations

import asyncio
import fnmatch
import logging
import time
from typing import Any

from .config import AnnouncementsConfig
from .homeassistant.client import HomeAssistantClient

log = logging.getLogger(__name__)


class AnnouncementHub:
    def __init__(self, maxsize: int = 50) -> None:
        self.queue: asyncio.Queue[str] = asyncio.Queue(maxsize=maxsize)

    def announce(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        try:
            self.queue.put_nowait(text)
        except asyncio.QueueFull:
            log.warning("Announcement queue full; dropping: %s", text)

    async def get(self) -> str:
        return await self.queue.get()


class _SafeDict(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


class HAStateAnnouncer:
    """Turns matching ``state_changed`` events into announcements."""

    def __init__(self, cfg: AnnouncementsConfig, hub: AnnouncementHub, ha: HomeAssistantClient) -> None:
        self.cfg = cfg
        self.hub = hub
        self.ha = ha
        self._last_fired: dict[tuple[int, str], float] = {}

    def attach(self) -> None:
        if self.cfg.enabled and self.cfg.rules:
            self.ha.add_listener(self._on_state_changed)
            log.info("Announcement rules active: %d", len(self.cfg.rules))

    def _on_state_changed(self, entity_id: str, old: dict[str, Any] | None, new: dict[str, Any] | None) -> None:
        if not old or not new:
            return
        old_state, new_state = str(old.get("state")), str(new.get("state"))
        if old_state == new_state:
            return  # attribute-only update
        if "unavailable" in (old_state, new_state):
            return  # reconnect noise, not a real event
        for index, rule in enumerate(self.cfg.rules):
            if not fnmatch.fnmatch(entity_id, rule.entity_id):
                continue
            if rule.to is not None and new_state != rule.to:
                continue
            if rule.from_state is not None and old_state != rule.from_state:
                continue
            key = (index, entity_id)
            now = time.monotonic()
            if now - self._last_fired.get(key, -1e9) < rule.cooldown_seconds:
                continue
            self._last_fired[key] = now
            info = self.ha.entity(entity_id)
            message = rule.message.format_map(_SafeDict(
                entity_id=entity_id,
                name=info.name if info else entity_id,
                area=(info.area if info and info.area else "unassigned zone"),
                state=new_state,
                old_state=old_state,
            ))
            self.hub.announce(message)
