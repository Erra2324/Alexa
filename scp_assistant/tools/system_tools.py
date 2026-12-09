"""System tools: host status and timers.

The current date/time is *not* a tool: it is attached to every request in the
reinforcement note (see ``Agent``), which saves a full tool round trip for one
of the most common questions.
"""

import asyncio
import logging
import platform
import time
from typing import Annotated, Any, Optional

from .base import ToolContext, ToolError, ToolRegistry

log = logging.getLogger(__name__)


def register(registry: ToolRegistry, ctx: ToolContext) -> None:
    timers: dict[str, tuple[asyncio.Task[None], float]] = {}

    @registry.tool(description="Report host system status: CPU, memory, battery, uptime, loaded AI model, facility link.")
    async def get_system_status() -> dict[str, Any]:
        import psutil  # local import: optional dependency for this tool only

        vm = psutil.virtual_memory()
        status: dict[str, Any] = {
            "host": platform.node(),
            "platform": f"{platform.system()} {platform.machine()}",
            "cpu_load_pct": await asyncio.to_thread(psutil.cpu_percent, 0.3),
            "memory_used_pct": vm.percent,
            "memory_available_gb": round(vm.available / 1024**3, 1),
            "uptime_hours": round((time.time() - psutil.boot_time()) / 3600, 1),
        }
        battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
        if battery is not None:
            status["battery_pct"] = round(battery.percent)
            status["on_mains_power"] = bool(battery.power_plugged)
        if ctx.llm is not None:
            status["language_model"] = ctx.llm.describe()
            loaded = await ctx.llm.loaded_models()
            if loaded:
                status["models_in_memory"] = loaded
        if ctx.ha is not None:
            status["home_assistant"] = "online" if ctx.ha.available else f"offline ({ctx.ha.last_error})"
        status["active_timers"] = len(timers)
        return status

    @registry.tool(description="Start a countdown timer that is announced when it elapses.")
    async def set_timer(
        duration_seconds: Annotated[int, "Total duration in seconds (5 minutes = 300)"],
        label: Annotated[str, "Short name, e.g. 'tea'"] = "timer",
    ) -> dict[str, Any]:
        if not 1 <= duration_seconds <= 24 * 3600:
            raise ToolError("Timer duration must be between 1 second and 24 hours.")
        label = label.strip().lower() or "timer"
        if label in timers:
            timers.pop(label)[0].cancel()

        async def _run() -> None:
            try:
                await asyncio.sleep(duration_seconds)
                timers.pop(label, None)
                text = ctx.personality.line("timer_done", label=label) if ctx.personality else f"Timer {label} elapsed."
                ctx.announce(text)
            except asyncio.CancelledError:
                pass

        task = asyncio.create_task(_run(), name=f"timer-{label}")
        timers[label] = (task, time.monotonic() + duration_seconds)
        return {"label": label, "duration_seconds": duration_seconds, "status": "running"}

    @registry.tool(description="List running timers with remaining time.")
    async def list_timers() -> dict[str, Any]:
        now = time.monotonic()
        return {
            "timers": [{"label": k, "remaining_seconds": int(end - now)} for k, (_, end) in sorted(timers.items())]
        }

    @registry.tool(description="Cancel a timer by label, or all timers if no label is given.")
    async def cancel_timer(label: Annotated[Optional[str], "Timer label; omit to cancel all"] = None) -> dict[str, Any]:
        if label:
            key = label.strip().lower()
            if key not in timers:
                raise ToolError(f"No running timer named '{label}'. Running: {', '.join(timers) or 'none'}")
            timers.pop(key)[0].cancel()
            return {"cancelled": [key]}
        cancelled = list(timers)
        for task, _ in timers.values():
            task.cancel()
        timers.clear()
        return {"cancelled": cancelled}
