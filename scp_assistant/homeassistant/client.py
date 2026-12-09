"""Home Assistant client: REST for commands, WebSocket for live state.

* **REST** (``/api/services/...``) is used for every command: stateless,
  easy to retry, and returns the states that changed.
* **WebSocket** keeps a local state cache current (``state_changed`` events),
  loads the area/device/entity registries (the REST API has no area data),
  and powers real-time announcements. It reconnects with exponential backoff
  and re-syncs all states after every reconnect so no event is missed.
* A small **circuit breaker** marks Home Assistant as offline after a
  connection failure. For ``retry_after_seconds`` every call fails instantly
  with a clear message instead of making the user wait for a timeout.
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import logging
import ssl
import time
from dataclasses import dataclass
from typing import Any, Callable

import httpx

from ..config import HomeAssistantConfig

log = logging.getLogger(__name__)

StateListener = Callable[[str, "dict[str, Any] | None", "dict[str, Any] | None"], None]


class HomeAssistantError(RuntimeError):
    """A request to Home Assistant failed."""


class HomeAssistantUnavailable(HomeAssistantError):
    """Home Assistant cannot be reached (network down, HA restarting, ...)."""


class HomeAssistantAuthError(HomeAssistantError):
    """The access token was rejected."""


@dataclass
class EntityInfo:
    entity_id: str
    name: str
    domain: str
    area: str | None
    state: str
    attributes: dict[str, Any]

    def brief(self) -> dict[str, Any]:
        out: dict[str, Any] = {"entity_id": self.entity_id, "name": self.name, "state": self.state}
        if self.area:
            out["area"] = self.area
        unit = self.attributes.get("unit_of_measurement")
        if unit:
            out["unit"] = unit
        return out


class HomeAssistantClient:
    def __init__(self, cfg: HomeAssistantConfig, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.cfg = cfg
        self.base_url = cfg.url.rstrip("/")
        self._http = httpx.AsyncClient(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {cfg.token}", "Content-Type": "application/json"},
            timeout=httpx.Timeout(cfg.timeout, connect=min(cfg.timeout, 4.0)),
            verify=cfg.verify_ssl,
            transport=transport,
        )
        self._states: dict[str, dict[str, Any]] = {}
        self._entity_area: dict[str, str] = {}
        self._hidden: set[str] = set()
        self._exposed: set[str] | None = None
        self._listeners: list[StateListener] = []
        self._available = False
        self._down_until = 0.0
        self._last_error: str | None = None
        self._ws_task: asyncio.Task[None] | None = None
        self._closing = False
        self.registries_loaded = False

    # ------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        """Fetch initial state and start the WebSocket. Never raises."""
        try:
            await self.refresh_states()
            await self._load_areas_via_template()
            log.info("Home Assistant connected: %d entities", len(self._states))
        except HomeAssistantError as exc:
            log.warning("Home Assistant not available at start-up: %s", exc)
        if self.cfg.websocket:
            self._ws_task = asyncio.create_task(self._ws_loop(), name="ha-websocket")

    async def close(self) -> None:
        self._closing = True
        if self._ws_task:
            self._ws_task.cancel()
            try:
                await self._ws_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        await self._http.aclose()

    @property
    def available(self) -> bool:
        return self._available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def add_listener(self, listener: StateListener) -> None:
        self._listeners.append(listener)

    # ------------------------------------------------------------------ REST
    def _mark_down(self, reason: str) -> None:
        if self._available:
            log.warning("Home Assistant marked unavailable: %s", reason)
        self._available = False
        self._last_error = reason
        self._down_until = time.monotonic() + self.cfg.retry_after_seconds

    def _mark_up(self) -> None:
        if not self._available:
            log.info("Home Assistant reachable")
        self._available = True
        self._last_error = None
        self._down_until = 0.0

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        if not self._available and time.monotonic() < self._down_until:
            raise HomeAssistantUnavailable(f"Home Assistant unreachable ({self._last_error}); retry pending")
        try:
            resp = await self._http.request(method, path, **kwargs)
        except (httpx.ConnectError, httpx.TimeoutException, httpx.RemoteProtocolError) as exc:
            self._mark_down(f"{exc.__class__.__name__}: {exc}")
            raise HomeAssistantUnavailable(f"Home Assistant unreachable at {self.base_url}") from exc
        except httpx.HTTPError as exc:
            raise HomeAssistantError(f"HTTP error talking to Home Assistant: {exc}") from exc

        if resp.status_code == 401:
            self._last_error = "token rejected"
            raise HomeAssistantAuthError("Home Assistant rejected the access token (HA_TOKEN)")
        if resp.status_code in (502, 503, 504):
            self._mark_down(f"HTTP {resp.status_code}")
            raise HomeAssistantUnavailable(f"Home Assistant returned {resp.status_code} (starting up?)")
        self._mark_up()
        if resp.status_code == 404:
            raise HomeAssistantError(f"Not found: {path}")
        if resp.status_code >= 400:
            raise HomeAssistantError(f"Home Assistant returned HTTP {resp.status_code}: {resp.text[:200]}")
        if not resp.content:
            return None
        if "json" in resp.headers.get("content-type", ""):
            return resp.json()
        return resp.text

    async def ping(self) -> bool:
        data = await self._request("GET", "/api/")
        return isinstance(data, dict) and "message" in data

    async def refresh_states(self) -> None:
        data = await self._request("GET", "/api/states")
        if isinstance(data, list):
            self._states = {s["entity_id"]: s for s in data if "entity_id" in s}

    async def fetch_state(self, entity_id: str) -> dict[str, Any] | None:
        try:
            state = await self._request("GET", f"/api/states/{entity_id}")
        except HomeAssistantError as exc:
            if "Not found" in str(exc):
                return None
            raise
        if isinstance(state, dict):
            self._states[entity_id] = state
        return state

    async def call_service(
        self,
        domain: str,
        service: str,
        data: dict[str, Any] | None = None,
        return_response: bool = False,
    ) -> Any:
        path = f"/api/services/{domain}/{service}"
        if return_response:
            path += "?return_response"
        result = await self._request("POST", path, json=data or {})
        # Apply returned states immediately so tools can report the new state
        # even if the WebSocket event has not arrived yet.
        changed = result.get("changed_states", []) if isinstance(result, dict) else result
        for state in changed or []:
            if isinstance(state, dict) and "entity_id" in state:
                self._states[state["entity_id"]] = state
        return result

    async def render_template(self, template: str) -> str:
        result = await self._request("POST", "/api/template", json={"template": template})
        return result if isinstance(result, str) else json.dumps(result)

    async def get_calendar_events(self, entity_id: str, start: str, end: str) -> list[dict[str, Any]]:
        data = await self._request("GET", f"/api/calendars/{entity_id}", params={"start": start, "end": end})
        return data if isinstance(data, list) else []

    async def _load_areas_via_template(self) -> None:
        """Area mapping via the template API (used until the WebSocket registry loads)."""
        if self._entity_area:
            return
        template = "{% for s in states %}{{ s.entity_id }}\t{{ area_name(s.entity_id) or '' }}\n{% endfor %}"
        try:
            text = await self.render_template(template)
        except HomeAssistantError as exc:
            log.debug("Area template lookup failed: %s", exc)
            return
        for line in text.splitlines():
            entity_id, _, area = line.partition("\t")
            if entity_id and area.strip():
                self._entity_area[entity_id.strip()] = area.strip()

    # ------------------------------------------------------------- queries
    def _visible(self, entity_id: str) -> bool:
        if entity_id in self._hidden:
            return False
        if self._exposed is not None and entity_id not in self._exposed:
            return False
        if self.cfg.include_entities and not any(fnmatch.fnmatch(entity_id, p) for p in self.cfg.include_entities):
            return False
        return not any(fnmatch.fnmatch(entity_id, p) for p in self.cfg.exclude_entities)

    def entity(self, entity_id: str) -> EntityInfo | None:
        state = self._states.get(entity_id)
        if not state:
            return None
        attrs = state.get("attributes") or {}
        domain = entity_id.split(".", 1)[0]
        return EntityInfo(
            entity_id=entity_id,
            name=attrs.get("friendly_name") or entity_id.split(".", 1)[-1].replace("_", " "),
            domain=domain,
            area=self._entity_area.get(entity_id),
            state=str(state.get("state", "unknown")),
            attributes=attrs,
        )

    def raw_state(self, entity_id: str) -> dict[str, Any] | None:
        """The cached HA state object (includes last_changed/last_updated)."""
        return self._states.get(entity_id)

    def entities(self, domains: list[str] | set[str] | None = None) -> list[EntityInfo]:
        allowed = set(self.cfg.allowed_domains)
        wanted = set(domains) & allowed if domains else allowed
        out = []
        for entity_id in sorted(self._states):
            domain = entity_id.split(".", 1)[0]
            if domain in wanted and self._visible(entity_id):
                info = self.entity(entity_id)
                if info:
                    out.append(info)
        return out

    def area_names(self) -> list[str]:
        return sorted(set(self._entity_area.values()))

    # ------------------------------------------------------------ WebSocket
    def _ws_url(self) -> str:
        if self.base_url.startswith("https://"):
            return "wss://" + self.base_url[len("https://"):] + "/api/websocket"
        return "ws://" + self.base_url.removeprefix("http://") + "/api/websocket"

    async def _ws_loop(self) -> None:
        import websockets  # imported lazily so the REST-only path has no hard dependency

        backoff = 1.0
        ssl_ctx: ssl.SSLContext | None = None
        if self.base_url.startswith("https://"):
            ssl_ctx = ssl.create_default_context()
            if not self.cfg.verify_ssl:
                ssl_ctx.check_hostname = False
                ssl_ctx.verify_mode = ssl.CERT_NONE

        while not self._closing:
            try:
                async with websockets.connect(
                    self._ws_url(),
                    ssl=ssl_ctx,
                    open_timeout=10,
                    ping_interval=30,
                    ping_timeout=20,
                    max_size=32 * 1024 * 1024,  # registries of large installs exceed 1 MB
                ) as ws:
                    await self._ws_authenticate(ws)
                    await self._ws_load_registries(ws)
                    await ws.send(json.dumps({"id": 1000, "type": "subscribe_events", "event_type": "state_changed"}))
                    await self.refresh_states()  # re-sync anything missed while disconnected
                    self._mark_up()
                    log.info("Home Assistant WebSocket subscribed to state changes")
                    backoff = 1.0
                    async for raw in ws:
                        self._ws_handle(raw)
            except asyncio.CancelledError:
                raise
            except HomeAssistantAuthError as exc:
                log.error("WebSocket authentication failed: %s. Live updates disabled.", exc)
                return
            except Exception as exc:  # noqa: BLE001 - reconnect on anything
                if not self._closing:
                    # First failure is a warning; repeated retries only go to the file log.
                    level = logging.WARNING if backoff == 1.0 else logging.DEBUG
                    log.log(level, "Home Assistant WebSocket disconnected (%s); retrying with backoff", exc)
                    self._mark_down(f"WebSocket: {exc.__class__.__name__}")
            if self._closing:
                return
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60.0)

    async def _ws_authenticate(self, ws: Any) -> None:
        hello = json.loads(await ws.recv())
        if hello.get("type") != "auth_required":
            raise HomeAssistantError(f"Unexpected WebSocket greeting: {hello}")
        await ws.send(json.dumps({"type": "auth", "access_token": self.cfg.token}))
        reply = json.loads(await ws.recv())
        if reply.get("type") != "auth_ok":
            raise HomeAssistantAuthError(reply.get("message", "auth_invalid"))

    async def _ws_command(self, ws: Any, msg_id: int, payload: dict[str, Any]) -> Any:
        await ws.send(json.dumps({"id": msg_id, **payload}))
        while True:
            reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
            if reply.get("id") == msg_id and reply.get("type") == "result":
                if not reply.get("success"):
                    raise HomeAssistantError(f"{payload['type']} failed: {reply.get('error')}")
                return reply.get("result")

    async def _ws_load_registries(self, ws: Any) -> None:
        """Build entity -> area mapping and hidden set from the registries."""
        try:
            areas = await self._ws_command(ws, 1, {"type": "config/area_registry/list"})
            devices = await self._ws_command(ws, 2, {"type": "config/device_registry/list"})
            entities = await self._ws_command(ws, 3, {"type": "config/entity_registry/list"})
        except HomeAssistantError as exc:
            log.warning("Could not load HA registries (%s); area names may be missing", exc)
            return

        area_names = {a["area_id"]: a.get("name", a["area_id"]) for a in areas or []}
        device_area = {d["id"]: d.get("area_id") for d in devices or []}
        mapping: dict[str, str] = {}
        hidden: set[str] = set()
        for entry in entities or []:
            entity_id = entry.get("entity_id")
            if not entity_id:
                continue
            area_id = entry.get("area_id") or device_area.get(entry.get("device_id"))
            if area_id and area_id in area_names:
                mapping[entity_id] = area_names[area_id]
            # Hidden, disabled and config/diagnostic entities only add noise for the model.
            if entry.get("hidden_by") or entry.get("disabled_by") or entry.get("entity_category"):
                hidden.add(entity_id)
        self._entity_area = mapping or self._entity_area
        self._hidden = hidden

        if self.cfg.respect_assist_exposure:
            try:
                exposed = await self._ws_command(ws, 4, {"type": "homeassistant/expose_entity/list"})
                table = (exposed or {}).get("exposed_entities", {})
                self._exposed = {eid for eid, opts in table.items() if opts.get("conversation")}
                log.info("Respecting Assist exposure: %d entities exposed", len(self._exposed))
            except HomeAssistantError as exc:
                log.warning("Could not read Assist exposure settings (%s); exposing all allowed domains", exc)
        self.registries_loaded = True

    def _ws_handle(self, raw: str | bytes) -> None:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return
        if msg.get("type") != "event":
            return
        data = (msg.get("event") or {}).get("data") or {}
        entity_id = data.get("entity_id")
        if not entity_id:
            return
        old, new = data.get("old_state"), data.get("new_state")
        if new is None:
            self._states.pop(entity_id, None)
        else:
            self._states[entity_id] = new
        for listener in list(self._listeners):
            try:
                listener(entity_id, old, new)
            except Exception:  # noqa: BLE001
                log.exception("State listener failed")
