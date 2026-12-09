"""Microphone capture and speaker playback (sounddevice / PortAudio).

The microphone always delivers 16 kHz mono int16 blocks of 1280 samples
(80 ms) - exactly what openWakeWord expects, and divisible into 20 ms frames
for WebRTC VAD. If the device refuses 16 kHz the stream is opened at its
native rate and resampled.

The audio callback runs on a PortAudio thread; blocks are handed to asyncio
with ``call_soon_threadsafe``. While the assistant speaks the microphone is
*muted* (blocks are dropped) so the assistant does not hear itself and
re-trigger the wake word or transcribe its own voice.
"""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
BLOCK_SAMPLES = 1280  # 80 ms


def _import_sounddevice() -> Any:
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "sounddevice/PortAudio is not available. Install the voice dependencies "
            "(pip install -r requirements.txt); on Linux also 'apt install libportaudio2'."
        ) from exc
    return sd


def list_devices() -> str:
    sd = _import_sounddevice()
    return str(sd.query_devices())


def _resample(block: np.ndarray, src_rate: int, dst_rate: int = SAMPLE_RATE) -> np.ndarray:
    if src_rate == dst_rate:
        return block
    try:
        from scipy.signal import resample_poly

        g = math.gcd(src_rate, dst_rate)
        out = resample_poly(block.astype(np.float32), dst_rate // g, src_rate // g)
    except ImportError:  # linear interpolation fallback
        n_out = int(round(len(block) * dst_rate / src_rate))
        out = np.interp(np.linspace(0, len(block) - 1, n_out), np.arange(len(block)), block.astype(np.float32))
    return np.clip(out, -32768, 32767).astype(np.int16)


class MicrophoneStream:
    def __init__(self, device: int | str | None = None, queue_blocks: int = 64) -> None:
        self.device = device
        self._queue: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=queue_blocks)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stream: Any = None
        self._muted = False
        self._native_rate = SAMPLE_RATE

    def start(self) -> None:
        sd = _import_sounddevice()
        self._loop = asyncio.get_running_loop()
        try:
            self._stream = self._open(sd, SAMPLE_RATE)
        except Exception as exc:  # noqa: BLE001 - device may not support 16 kHz
            info = sd.query_devices(self.device, "input")
            self._native_rate = int(info["default_samplerate"])
            log.info("Microphone does not accept 16 kHz (%s); capturing at %d Hz and resampling",
                     exc, self._native_rate)
            self._stream = self._open(sd, self._native_rate)
        self._stream.start()
        log.info("Microphone started (device=%s, rate=%d)", self.device, self._native_rate)

    def _open(self, sd: Any, rate: int) -> Any:
        blocksize = int(BLOCK_SAMPLES * rate / SAMPLE_RATE)
        return sd.InputStream(
            samplerate=rate,
            channels=1,
            dtype="int16",
            blocksize=blocksize,
            device=self.device,
            callback=self._callback,
        )

    def _callback(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        if status:
            log.debug("Audio input status: %s", status)
        block = indata[:, 0].copy()
        if self._native_rate != SAMPLE_RATE:
            block = _resample(block, self._native_rate)
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._push, block)

    def _push(self, block: np.ndarray) -> None:
        if self._muted:
            return
        if self._queue.full():  # never block the audio thread; drop the oldest audio
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self._queue.put_nowait(block)

    async def read(self) -> np.ndarray:
        return await self._queue.get()

    def flush(self) -> None:
        while not self._queue.empty():
            self._queue.get_nowait()

    def mute(self) -> None:
        self._muted = True
        self.flush()

    def unmute(self) -> None:
        self.flush()
        self._muted = False

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None


class AudioPlayer:
    def __init__(self, device: int | str | None = None) -> None:
        self.device = device
        self._sd = _import_sounddevice()

    def play_blocking(self, audio: np.ndarray, sample_rate: int) -> None:
        """Play float32 [-1, 1] or int16 audio and wait until finished."""
        if audio.size == 0:
            return
        self._sd.play(audio, sample_rate, device=self.device)
        self._sd.wait()

    def stop(self) -> None:
        self._sd.stop()

    @staticmethod
    def make_chime(kind: str = "wake", sample_rate: int = 22050) -> np.ndarray:
        """Two short sine tones - a terse terminal-style acknowledgement."""
        freqs = {"wake": (880.0, 1320.0), "done": (1320.0, 880.0), "error": (440.0, 330.0)}[kind]
        parts = []
        for f in freqs:
            t = np.arange(int(0.09 * sample_rate)) / sample_rate
            tone = 0.25 * np.sin(2 * np.pi * f * t)
            fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.01)  # 10 ms fades avoid clicks
            parts.append((tone * fade).astype(np.float32))
            parts.append(np.zeros(int(0.03 * sample_rate), dtype=np.float32))
        return np.concatenate(parts)
