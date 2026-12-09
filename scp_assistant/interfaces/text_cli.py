"""Text console: the quickest way to test the agent and tools without audio.

Commands: /help /reset /model <name> /tools /status /quit
With ``--speak`` the replies are also spoken through Piper.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sys
from typing import Any

from ..agent import ResponseSink
from ..app import AssistantApp

log = logging.getLogger(__name__)

_TTY = sys.stdout.isatty()
DIM, BOLD, AMBER, RED, RESET = (
    ("\033[2m", "\033[1m", "\033[33m", "\033[31m", "\033[0m") if _TTY else ("", "", "", "", "")
)

HELP = """Commands:
  /help            show this help
  /reset           purge conversation context
  /model <name>    switch the Ollama model, e.g. /model qwen2.5:7b
  /tools           list available tools
  /status          component status
  /quit            exit"""


class TextSink(ResponseSink):
    def __init__(self, designation: str, speech_stream: Any = None) -> None:
        self.prefix = f"{AMBER}[{designation}]{RESET} "
        self.speech = speech_stream
        self._first = True

    async def sentence(self, text: str) -> None:
        if self._first:
            print(self.prefix, end="")
            self._first = False
        print(text, end=" ", flush=True)
        if self.speech:
            await self.speech.feed(text)

    async def tool_activity(self, name: str, arguments: dict[str, Any]) -> None:
        args = ", ".join(f"{k}={v!r}" for k, v in arguments.items())
        if not self._first:
            print()
            self._first = True
        print(f"{DIM}  > executing {name}({args}){RESET}", flush=True)

    async def complete(self) -> None:
        print("\n" if not self._first else "", end="", flush=True)
        if self.speech:
            await self.speech.close()


async def run_text(app: AssistantApp, speak: bool = False) -> None:
    assert app.agent and app.personality and app.registry
    s = app.settings
    speaker = None
    if speak:
        from ..voice.audio import AudioPlayer
        from ..voice.speaker import Speaker
        from ..voice.tts import PiperTTS

        tts = await asyncio.to_thread(PiperTTS, s.tts)
        speaker = Speaker(tts, AudioPlayer(s.audio.output_device), language=s.stt.language or "en")

    print(f"{BOLD}{app.personality.line('greeting')}{RESET}")
    for line in app.status_lines():
        print(f"{RED}{line}{RESET}")
    print(f"{DIM}Model: {app.llm.describe() if app.llm else '-'} | /help for commands{RESET}\n")

    async def announcements() -> None:
        while True:
            text = await app.hub.get()
            while app.agent.busy:
                await asyncio.sleep(0.2)
            print(f"\n{AMBER}[NOTICE]{RESET} {text}\n{s.assistant.operator_title}> ", end="", flush=True)
            if speaker:
                await speaker.say(text)

    notice_task = asyncio.create_task(announcements())
    prompt = f"{s.assistant.operator_title}> "
    try:
        while True:
            try:
                line = (await asyncio.to_thread(input, prompt)).strip()
            except EOFError:
                break
            if not line:
                continue
            if line.startswith("/"):
                if await _command(app, line):
                    break
                continue
            stream = speaker.open_stream() if speaker else None
            await app.agent.handle(line, TextSink(s.assistant.designation, stream), source="text")
    finally:
        notice_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await notice_task
        print(f"{DIM}{app.personality.line('shutdown')}{RESET}")


async def _command(app: AssistantApp, line: str) -> bool:
    """Handle a slash command. Returns True to quit."""
    assert app.agent and app.registry and app.personality
    cmd, _, arg = line.partition(" ")
    cmd = cmd.lower()
    if cmd in ("/quit", "/exit"):
        return True
    if cmd == "/help":
        print(HELP)
    elif cmd == "/reset":
        app.agent.reset()
        print(app.personality.line("reset"))
    elif cmd == "/model":
        if not arg.strip():
            print(f"Current model: {app.agent.llm.describe()}")
        else:
            print(await app.switch_model(arg.strip()))
    elif cmd == "/tools":
        for name in app.registry.names():
            tool = app.registry.get(name)
            print(f"  {name:<24} {tool.description if tool else ''}")
    elif cmd == "/status":
        health = await app.agent.llm.health()
        print(f"  LLM:            {health.get('detail')}")
        if app.ha:
            state = "online" if app.ha.available else f"offline ({app.ha.last_error})"
            print(f"  Home Assistant: {state}, {len(app.ha.entities())} visible entities")
        else:
            print("  Home Assistant: not configured")
        print(f"  Context turns:  {len(app.agent.memory)}")
    else:
        print(f"Unknown command {cmd}. /help lists commands.")
    return False
