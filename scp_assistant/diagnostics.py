"""``python main.py --check``: verify every component before the first real run."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from typing import Any

from .config import Settings, resolve_path
from .homeassistant.client import HomeAssistantClient, HomeAssistantError
from .llm import build_llm
from .personality import load_personality

_MARK = {"OK": "[ NOMINAL  ]", "WARN": "[ DEGRADED ]", "FAIL": "[ FAILURE  ]", "INFO": "[   INFO   ]"}


class _Report:
    def __init__(self) -> None:
        self.failures = 0

    def line(self, status: str, component: str, detail: str) -> None:
        if status == "FAIL":
            self.failures += 1
        print(f"{_MARK[status]} {component:<22} {detail}")


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


async def _check_ha_websocket(ha_cfg: Any) -> tuple[str, str]:
    try:
        import websockets
    except ImportError:
        return "FAIL", "websockets package missing"
    client = HomeAssistantClient(ha_cfg)
    try:
        async with websockets.connect(client._ws_url(), open_timeout=6) as ws:
            hello = json.loads(await ws.recv())
            await ws.send(json.dumps({"type": "auth", "access_token": ha_cfg.token}))
            reply = json.loads(await ws.recv())
            if hello.get("type") == "auth_required" and reply.get("type") == "auth_ok":
                return "OK", f"authenticated (HA {reply.get('ha_version', '?')})"
            return "FAIL", f"authentication failed: {reply.get('message', reply.get('type'))}"
    except Exception as exc:  # noqa: BLE001
        return "WARN", f"WebSocket unavailable ({exc.__class__.__name__}); live updates disabled"
    finally:
        await client.close()


async def run_diagnostics(settings: Settings) -> int:
    r = _Report()
    print("FOUNDATION AUTOMATED SYSTEMS - COMPONENT DIAGNOSTIC")
    print("=" * 72)

    # Personality ------------------------------------------------------------
    try:
        p = load_personality(resolve_path(settings.personality.directory), settings.personality.profile)
        r.line("OK", "Directive profile", f"{settings.personality.profile} ({p.source_path})")
    except Exception as exc:  # noqa: BLE001
        r.line("FAIL", "Directive profile", str(exc))

    # LLM --------------------------------------------------------------------
    llm = build_llm(settings.llm)
    health = await llm.health()
    if "primary" in health:  # failover configured: report both models separately
        primary, fallback = health["primary"], health["fallback"]
        r.line("OK" if primary.get("ok") else "FAIL", "Language model", str(primary.get("detail")))
        r.line("OK" if fallback.get("ok") else "WARN", "Fallback model", str(fallback.get("detail")))
        health = primary
    else:
        r.line("OK" if health.get("ok") else "FAIL", "Language model", str(health.get("detail")))
    if health.get("capabilities"):
        r.line("INFO", "Model capabilities", ", ".join(health["capabilities"]))
    loaded = await llm.loaded_models()
    if loaded:
        r.line("INFO", "Models in memory", ", ".join(loaded))
    await llm.aclose()

    # Home Assistant ---------------------------------------------------------
    ha_cfg = settings.homeassistant
    if not ha_cfg.enabled:
        r.line("INFO", "Home Assistant", "disabled in config")
    elif not ha_cfg.token:
        r.line("FAIL", "Home Assistant", "HA_TOKEN is empty (see README: Long-Lived Access Token)")
    else:
        ha = HomeAssistantClient(ha_cfg)
        try:
            await ha.ping()
            await ha.refresh_states()
            r.line("OK", "Home Assistant REST", f"{ha.base_url}: {len(ha.entities())} usable entities")
        except HomeAssistantError as exc:
            r.line("FAIL", "Home Assistant REST", str(exc))
        finally:
            await ha.close()
        if ha_cfg.websocket:
            status, detail = await _check_ha_websocket(ha_cfg)
            r.line(status, "Home Assistant WS", detail)

    # Voice stack --------------------------------------------------------------
    packages = {
        "sounddevice": "audio I/O",
        "faster_whisper": "speech recognition",
        "openwakeword": "wake word",
        "webrtcvad": "voice activity detection",
    }
    for module, purpose in packages.items():
        r.line("OK" if _has(module) else "WARN", module, purpose if _has(module) else f"not installed ({purpose})")
    piper_ok = _has("piper_tts") or _has("piper")
    r.line("OK" if piper_ok else "WARN", "piper-tts", "speech synthesis" if piper_ok else "not installed")

    voice = resolve_path(settings.tts.voice_path)
    if voice.exists() and voice.with_suffix(voice.suffix + ".json").exists():
        r.line("OK", "Piper voice", voice.name)
    else:
        r.line("WARN", "Piper voice", f"missing {voice} (python scripts/fetch_models.py)")

    if _has("sounddevice"):
        try:
            import sounddevice as sd

            inp = sd.query_devices(settings.audio.input_device, "input")["name"]
            out = sd.query_devices(settings.audio.output_device, "output")["name"]
            r.line("OK", "Audio devices", f"in: {inp} | out: {out}")
        except Exception as exc:  # noqa: BLE001
            r.line("WARN", "Audio devices", f"{exc} (python main.py --list-devices)")

    print("=" * 72)
    verdict = "ALL SYSTEMS NOMINAL" if r.failures == 0 else f"{r.failures} COMPONENT FAILURE(S) RECORDED"
    print(verdict)
    return 0 if r.failures == 0 else 1


def run(settings: Settings) -> int:
    return asyncio.run(run_diagnostics(settings))
