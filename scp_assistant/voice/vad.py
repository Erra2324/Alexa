"""Voice activity detection and utterance endpointing.

WebRTC VAD (``webrtcvad-wheels``) is tiny, CPU-cheap and robust enough for a
room microphone. If it is not installed the module falls back to an energy
detector with an adaptive noise floor, so the assistant still works.

``UtteranceRecorder`` turns the stream of 80 ms blocks into one utterance:
wait for speech -> record -> stop after ``silence_ms`` of trailing silence.
A pre-roll buffer keeps the 300 ms *before* speech was detected, otherwise the
first syllable ("TURN on the light") would be cut off.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import time

import numpy as np

from ..config import VADConfig
from .audio import BLOCK_SAMPLES, SAMPLE_RATE, MicrophoneStream

log = logging.getLogger(__name__)
BLOCK_MS = BLOCK_SAMPLES * 1000 // SAMPLE_RATE  # 80


class VoiceActivityDetector:
    def __init__(self, cfg: VADConfig) -> None:
        self.cfg = cfg
        self._vad = None
        if cfg.engine == "webrtc":
            try:
                import webrtcvad

                self._vad = webrtcvad.Vad(cfg.aggressiveness)
            except ImportError:
                log.warning("webrtcvad not installed; using energy-based VAD")
        self._noise_db = -50.0

    def is_speech(self, block: np.ndarray) -> bool:
        if self._vad is not None:
            frame = 320  # 20 ms at 16 kHz
            pcm = block.astype(np.int16).tobytes()
            voiced = sum(
                self._vad.is_speech(pcm[i * frame * 2:(i + 1) * frame * 2], SAMPLE_RATE)
                for i in range(len(block) // frame)
            )
            return voiced >= 2  # at least 40 of 80 ms voiced
        return self._energy_is_speech(block)

    def _energy_is_speech(self, block: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(block.astype(np.float32) ** 2))) + 1e-9
        db = 20 * np.log10(rms / 32768.0)
        speech = db > self._noise_db + self.cfg.energy_margin_db
        if not speech:  # slowly track the background level
            self._noise_db = 0.95 * self._noise_db + 0.05 * db
        return speech


class UtteranceRecorder:
    def __init__(self, cfg: VADConfig) -> None:
        self.cfg = cfg
        self.vad = VoiceActivityDetector(cfg)

    async def record(self, mic: MicrophoneStream, start_timeout_s: float | None) -> np.ndarray | None:
        """Return int16 audio of one utterance, or None (timeout / too short).

        ``start_timeout_s=None`` waits indefinitely for speech (continuous mode).
        """
        preroll: collections.deque[np.ndarray] = collections.deque(maxlen=max(1, self.cfg.preroll_ms // BLOCK_MS))
        recorded: list[np.ndarray] = []
        speech_blocks = 0
        consecutive_speech = 0
        trailing_silence_ms = 0
        started = False
        deadline = time.monotonic() + start_timeout_s if start_timeout_s else None
        max_blocks = int(self.cfg.max_utterance_s * 1000 / BLOCK_MS)

        while True:
            if not started and deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                try:
                    block = await asyncio.wait_for(mic.read(), timeout=remaining)
                except asyncio.TimeoutError:
                    return None
            else:
                block = await mic.read()

            speech = self.vad.is_speech(block)
            if not started:
                preroll.append(block)
                consecutive_speech = consecutive_speech + 1 if speech else 0
                if consecutive_speech >= 2:  # 160 ms of speech: a real onset, not a click
                    started = True
                    recorded.extend(preroll)
                    speech_blocks = consecutive_speech
                continue

            recorded.append(block)
            if speech:
                speech_blocks += 1
                trailing_silence_ms = 0
            else:
                trailing_silence_ms += BLOCK_MS
            if trailing_silence_ms >= self.cfg.silence_ms or len(recorded) >= max_blocks:
                break

        if speech_blocks * BLOCK_MS < self.cfg.min_speech_ms:
            return None
        return np.concatenate(recorded)
