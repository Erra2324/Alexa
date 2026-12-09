"""Voice interface: wake word / continuous / push-to-talk.

State machine (wake-word mode)::

    STANDBY --wake word--> ACK (chime) --> LISTEN --utterance--> TRANSCRIBE
       ^                                    |  ^                     |
       |                     no speech      |  |                     v
       +------------------------------------+  +--follow-up window-- RESPOND (stream TTS)

After a response the assistant keeps listening for ``follow_up_seconds``
without requiring the wake word again, which makes multi-step requests
("...and dim it to 30 percent") feel natural.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from typing import Any

from ..agent import ResponseSink
from ..app import AssistantApp
from ..voice.audio import AudioPlayer, MicrophoneStream
from ..voice.speaker import SpeechStream, Speaker
from ..voice.stt import SpeechToText
from ..voice.tts import PiperTTS
from ..voice.vad import UtteranceRecorder
from .text_cli import AMBER, DIM, RED, RESET

log = logging.getLogger(__name__)

CANCEL_PHRASES = {"never mind", "nevermind", "cancel", "stop", "forget it", "abort",
                  "abbrechen", "vergiss es", "egal"}
RESET_PHRASES = {"reset", "purge context", "clear context", "new session", "purge session",
                 "kontext löschen", "neue sitzung"}


def _norm(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


class VoiceSink(ResponseSink):
    def __init__(self, designation: str, stream: SpeechStream) -> None:
        self.prefix = f"{AMBER}[{designation}]{RESET} "
        self.stream = stream
        self._started = False

    async def sentence(self, text: str) -> None:
        if not self._started:
            print(self.prefix, end="")
            self._started = True
        print(text, end=" ", flush=True)
        await self.stream.feed(text)

    async def tool_activity(self, name: str, arguments: dict[str, Any]) -> None:
        if self._started:  # finish the partially printed answer line first
            print()
            self._started = False
        print(f"{DIM}  > executing {name}({arguments}){RESET}", flush=True)

    async def complete(self) -> None:
        if self._started:
            print()
        await self.stream.close()


class VoiceInterface:
    def __init__(self, app: AssistantApp, mode: str) -> None:
        self.app = app
        self.mode = mode
        self.s = app.settings
        self.mic: MicrophoneStream | None = None
        self.speaker: Speaker | None = None
        self.stt: SpeechToText | None = None
        self.recorder = UtteranceRecorder(self.s.vad)
        self.wake: Any = None
        # Held during a conversation and while an announcement is spoken.
        self._conversation = asyncio.Lock()

    async def run(self) -> None:
        assert self.app.agent and self.app.personality
        s = self.s
        print(f"{DIM}Initialising voice subsystems (speech recognition, synthesis"
              f"{', wake word' if self.mode == 'wakeword' else ''})...{RESET}")
        # Model loading is slow and blocking -> worker threads.
        self.stt = await asyncio.to_thread(SpeechToText, s.stt)
        self.stt.set_hints(self.app.stt_hint_words())
        tts = await asyncio.to_thread(PiperTTS, s.tts)
        if self.mode == "wakeword":
            from ..voice.wakeword import WakeWordDetector

            self.wake = await asyncio.to_thread(WakeWordDetector, s.wakeword)

        self.mic = MicrophoneStream(s.audio.input_device)
        self.mic.start()
        self.speaker = Speaker(
            tts,
            AudioPlayer(s.audio.output_device),
            self.mic,
            language=s.stt.language or "en",
            post_speech_silence=s.tts.post_speech_silence,
        )

        greeting = [self.app.personality.line("greeting"), *self.app.status_lines()]
        for line in greeting:
            print(f"{AMBER}[{s.assistant.designation}]{RESET} {line}")
        await self.speaker.say(" ".join(greeting))

        hint = {
            "wakeword": f"say '{s.wakeword.models[0].replace('_', ' ')}'",
            "continuous": "speak at any time",
            "push_to_talk": "press Enter, then speak",
        }[self.mode]
        print(f"{DIM}Standing by ({hint}). Ctrl+C to exit.{RESET}")

        notices = asyncio.create_task(self._announcements())
        try:
            if self.mode == "wakeword":
                await self._wakeword_loop()
            elif self.mode == "continuous":
                await self._continuous_loop()
            else:
                await self._push_to_talk_loop()
        finally:
            notices.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await notices
            self.mic.close()

    # ---------------------------------------------------------------- modes
    async def _wakeword_loop(self) -> None:
        assert self.mic and self.wake
        while True:
            block = await self.mic.read()
            if self._conversation.locked():
                continue
            # ~1-3 ms of ONNX inference per 80 ms block: fine on the event loop.
            detected, score = self.wake.process(block)
            if not detected:
                continue
            log.info("Wake word detected (score %.2f)", score)
            async with self._conversation:
                await self._session()
            self.wake.reset()
            self.mic.flush()

    async def _continuous_loop(self) -> None:
        assert self.mic
        while True:
            audio = await self.recorder.record(self.mic, start_timeout_s=None)
            if audio is None:
                continue
            async with self._conversation:
                text, stt_ms = await self._transcribe(audio)
                if text and not await self._handle_special(text):
                    await self._respond(text, stt_ms)
                self.mic.flush()

    async def _push_to_talk_loop(self) -> None:
        assert self.mic
        while True:
            try:
                await asyncio.to_thread(input, f"{DIM}[Enter] to transmit{RESET} ")
            except EOFError:
                return
            async with self._conversation:
                await self._session()

    # ------------------------------------------------------------- session
    async def _session(self) -> None:
        """Acknowledge, then listen/respond until the follow-up window closes."""
        assert self.mic and self.speaker and self.app.personality
        await self._acknowledge()
        timeout = self.s.vad.start_timeout_s
        first = True
        while True:
            self.mic.flush()
            print(f"{DIM}[listening]{RESET}", flush=True)
            audio = await self.recorder.record(self.mic, start_timeout_s=timeout)
            if audio is None:
                print(f"{DIM}[standby]{RESET}", flush=True)
                return
            text, stt_ms = await self._transcribe(audio)
            if not text:
                if first:
                    await self.speaker.say(self.app.personality.line("not_understood"))
                    first = False
                    continue
                return
            first = False
            if await self._handle_special(text):
                return
            await self._respond(text, stt_ms)
            if self.s.wakeword.follow_up_seconds <= 0 or self.mode != "wakeword":
                return
            timeout = self.s.wakeword.follow_up_seconds

    async def _acknowledge(self) -> None:
        assert self.speaker and self.app.personality
        ack = self.s.wakeword.ack
        if ack == "chime":
            await self.speaker.chime("wake")
        elif ack == "speech":
            await self.speaker.say(self.app.personality.line("wake_ack"))

    async def _transcribe(self, audio: Any) -> tuple[str, float]:
        assert self.stt
        try:
            result = await asyncio.to_thread(self.stt.transcribe, audio)
        except Exception:  # noqa: BLE001
            log.exception("Transcription failed")
            return "", 0.0
        log.info("STT (%.0f ms, %.1fs audio): %r", result.elapsed_ms, result.duration_s, result.text)
        return result.text, result.elapsed_ms

    async def _handle_special(self, text: str) -> bool:
        """Local voice commands that bypass the model. Returns True if handled."""
        assert self.speaker and self.app.agent and self.app.personality
        norm = _norm(text)
        if norm in CANCEL_PHRASES:
            print(f"{self.s.assistant.operator_title}> {text}")
            await self.speaker.say(self.app.personality.line("cancelled"))
            return True
        if norm in RESET_PHRASES:
            print(f"{self.s.assistant.operator_title}> {text}")
            self.app.agent.reset()
            await self.speaker.say(self.app.personality.line("reset"))
            return True
        return False

    async def _respond(self, text: str, stt_ms: float) -> None:
        assert self.speaker and self.app.agent
        print(f"{self.s.assistant.operator_title}> {text}")
        sink = VoiceSink(self.s.assistant.designation, self.speaker.open_stream())
        await self.app.agent.handle(text, sink, source="voice", meta={"stt_ms": stt_ms})

    async def _announcements(self) -> None:
        assert self.speaker
        while True:
            text = await self.app.hub.get()
            async with self._conversation:
                print(f"{RED}[NOTICE]{RESET} {text}")
                await self.speaker.say(text)
