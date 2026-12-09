"""Application wiring: builds every component from :class:`Settings`.

Start-up never fails because an *external* service is down: Home Assistant
offline -> degraded mode (tools report the outage); Ollama offline -> every
turn answers with a canned in-persona notice until it comes back. Only a
broken local configuration (invalid YAML, missing prompt file) aborts.
"""

from __future__ import annotations

import asyncio
import logging
import uuid

from .agent import Agent
from .announcements import AnnouncementHub, HAStateAnnouncer
from .config import Settings, resolve_path
from .homeassistant.client import HomeAssistantClient
from .homeassistant.inventory import build_inventory_text
from .llm import LLMBackend, build_llm, create_backend
from .llm.base import LLMError
from .logging_setup import InteractionLogger
from .personality import Personality, load_personality
from .tools.base import ToolContext, ToolRegistry, load_tool_modules

log = logging.getLogger(__name__)


class AssistantApp:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.session_id = uuid.uuid4().hex[:8]
        self.hub = AnnouncementHub()
        self.ha: HomeAssistantClient | None = None
        self.llm: LLMBackend | None = None
        self.personality: Personality | None = None
        self.registry: ToolRegistry | None = None
        self.agent: Agent | None = None
        self.tool_context: ToolContext | None = None
        self.llm_ok = False

    async def start(self, warmup: bool = True) -> None:
        s = self.settings
        data_dir = resolve_path(s.assistant.data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)

        # Personality (a broken profile is a configuration error -> raise).
        self.personality = load_personality(resolve_path(s.personality.directory), s.personality.profile)
        self.personality.bind(
            designation=s.assistant.designation,
            site_name=s.assistant.site_name,
            operator_title=s.assistant.operator_title,
            language=s.assistant.language,
        )

        # Home Assistant (optional, never fatal).
        ha_cfg = s.homeassistant
        if ha_cfg.enabled and ha_cfg.token:
            self.ha = HomeAssistantClient(ha_cfg)
            await self.ha.start()
            if s.announcements.enabled:
                HAStateAnnouncer(s.announcements, self.hub, self.ha).attach()
        elif ha_cfg.enabled:
            log.warning("Home Assistant enabled but HA_TOKEN is empty; facility tools disabled")

        # LLM.
        self.llm = build_llm(s.llm)

        # Tools.
        self.registry = ToolRegistry(default_timeout=s.tools.timeout_seconds, disabled=s.tools.disabled)
        ctx = ToolContext(
            settings=s,
            data_dir=data_dir,
            ha=self.ha,
            llm=self.llm,
            personality=self.personality,
            announce=self.hub.announce,
        )
        self.tool_context = ctx
        failed = load_tool_modules(self.registry, ctx, s.tools.modules)
        if failed:
            log.warning("Tool modules failed to load: %s", ", ".join(failed))
        log.info("Tools registered: %s", ", ".join(self.registry.names()))

        log_dir = resolve_path(s.logging.directory)
        interactions = InteractionLogger(log_dir / s.logging.interactions_file, self.session_id)
        self.agent = Agent(
            llm=self.llm,
            registry=self.registry,
            personality=self.personality,
            settings=s,
            interaction_log=interactions,
            inventory_provider=lambda: build_inventory_text(self.ha, s.homeassistant.inject_entities_max),
        )

        health = await self.llm.health()
        self.llm_ok = bool(health.get("ok"))
        if not self.llm_ok:
            log.warning("LLM health check: %s", health.get("detail"))
        if warmup and s.llm.warmup and self.llm_ok:
            await self._wait_for_ha_registry()
            try:
                await self.agent.warmup()
            except LLMError as exc:
                log.warning("Model warm-up failed: %s", exc)

    async def _wait_for_ha_registry(self, timeout: float = 4.0) -> None:
        """Give the WebSocket a moment to load areas before the prompt is rendered."""
        if not self.ha or not self.settings.homeassistant.websocket:
            return
        deadline = asyncio.get_running_loop().time() + timeout
        while not self.ha.registries_loaded and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.1)

    def status_lines(self) -> list[str]:
        """In-persona start-up notices for degraded components."""
        assert self.personality is not None
        lines = []
        if not self.llm_ok:
            lines.append(self.personality.line("degraded_llm"))
        if self.settings.homeassistant.enabled and (self.ha is None or not self.ha.available):
            lines.append(self.personality.line("degraded_ha"))
        return lines

    def stt_hint_words(self) -> list[str]:
        words = [self.settings.assistant.designation, *self.settings.stt.extra_hint_words]
        if self.ha:
            words += self.ha.area_names()
            words += [e.name for e in self.ha.entities()][:40]
        return words

    async def switch_model(self, model: str) -> str:
        """Hot-swap the primary model (text command ``/model``)."""
        assert self.agent is not None
        endpoint = self.settings.llm.model_copy(update={"model": model})
        new_llm = create_backend(endpoint, self.settings.llm)
        health = await new_llm.health()
        if not health.get("ok"):
            await new_llm.aclose()
            return f"Model switch refused: {health.get('detail')}"
        old = self.agent.llm
        self.agent.llm = new_llm
        self.llm = new_llm
        if self.tool_context:
            self.tool_context.llm = new_llm
        self.llm_ok = True
        self.agent.reset()
        await old.aclose()
        return f"Cognitive core reassigned to {model}."

    async def shutdown(self) -> None:
        if self.ha:
            await self.ha.close()
        if self.llm:
            await self.llm.aclose()
