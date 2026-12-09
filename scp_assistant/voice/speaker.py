"""Pipelined speech output.

``SpeechStream`` runs two tasks:

    sentences --(synth task, worker thread)--> audio queue --(play task)--> speaker

Sentence N+1 is synthesised while sentence N is playing, so there are no gaps
waiting for Piper. The microphone is muted from the first played sample until
``post_speech_silence`` after the last one (room echo / reverb tail).
"""

from __future__ import annotations

import asyncio
import logging

import numpy as np

from ..text_processing import normalize_for_speech
from .audio import AudioPlayer, MicrophoneStream
from .tts import PiperTTS

log = logging.getLogger(__name__)


class Speaker:
    def __init__(
        self,
        tts: PiperTTS,
        player: AudioPlayer,
        mic: MicrophoneStream | None = None,
        language: str = "en",
        post_speech_silence: float = 0.25,
    ) -> None:
        self.tts = tts
        self.player = player
        self.mic = mic
        self.language = language
        self.post_speech_silence = post_speech_silence
        self._play_lock = asyncio.Lock()

    def open_stream(self) -> "SpeechStream":
        return SpeechStream(self)

    async def say(self, text: str) -> None:
        stream = self.open_stream()
        await stream.feed(text)
        await stream.close()

    async def chime(self, kind: str = "wake") -> None:
        audio = AudioPlayer.make_chime(kind)
        async with self._play_lock:
            if self.mic is not None:
                self.mic.mute()
            try:
                await asyncio.to_thread(self.player.play_blocking, audio, 22050)
            finally:
                if self.mic is not None:
                    await asyncio.sleep(0.08)
                    self.mic.unmute()


class SpeechStream:
    def __init__(self, speaker: Speaker) -> None:
        self.speaker = speaker
        self._texts: asyncio.Queue[str | None] = asyncio.Queue()
        self._audio: asyncio.Queue[np.ndarray | None] = asyncio.Queue(maxsize=3)
        self._synth_task = asyncio.create_task(self._synth_loop(), name="tts-synth")
        self._play_task = asyncio.create_task(self._play_loop(), name="tts-play")

    async def feed(self, sentence: str) -> None:
        await self._texts.put(sentence)

    async def close(self) -> None:
        """Signal end of input and wait until everything has been spoken."""
        await self._texts.put(None)
        await asyncio.gather(self._synth_task, self._play_task, return_exceptions=True)

    async def _synth_loop(self) -> None:
        tts = self.speaker.tts
        try:
            while (text := await self._texts.get()) is not None:
                spoken = normalize_for_speech(text, self.speaker.language)
                if not spoken:
                    continue
                try:
                    audio = await asyncio.to_thread(tts.synthesize, spoken)
                except Exception:  # noqa: BLE001 - skip one bad sentence, keep talking
                    log.exception("TTS failed for %r", spoken[:80])
                    continue
                await self._audio.put(audio)
        finally:
            await self._audio.put(None)

    async def _play_loop(self) -> None:
        sp = self.speaker
        muted = False
        try:
            async with sp._play_lock:
                while (audio := await self._audio.get()) is not None:
                    if not muted and sp.mic is not None:
                        sp.mic.mute()
                        muted = True
                    try:
                        await asyncio.to_thread(sp.player.play_blocking, audio, sp.tts.sample_rate)
                    except Exception:  # noqa: BLE001
                        log.exception("Audio playback failed")
        finally:
            if muted and sp.mic is not None:
                await asyncio.sleep(sp.post_speech_silence)
                sp.mic.unmute()
