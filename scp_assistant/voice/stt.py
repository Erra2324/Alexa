"""Speech-to-text with faster-whisper (CTranslate2).

Apple Silicon notes: CTranslate2 has no Metal backend, so Whisper runs on the
CPU. With ``int8`` quantisation the M-series performance cores transcribe a
5-second command with ``small.en`` in well under a second, which leaves the
GPU (and unified-memory bandwidth) entirely to the LLM. ``distil-large-v3``
is more accurate but roughly 3-4x slower.

Whisper "hallucinates" on near-silence ("Thank you.", "you"). Three guards:
``vad_filter`` (Silero VAD inside faster-whisper), per-segment
``no_speech_prob``, and a blocklist of the classic phantom phrases.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

import numpy as np

from ..config import STTConfig, resolve_path

log = logging.getLogger(__name__)


@dataclass
class Transcription:
    text: str
    language: str | None
    duration_s: float
    elapsed_ms: float


class SpeechToText:
    def __init__(self, cfg: STTConfig) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("faster-whisper is not installed (pip install -r requirements.txt)") from exc
        self.cfg = cfg
        started = time.perf_counter()
        self.model = WhisperModel(
            cfg.model,
            device=cfg.device,
            compute_type=cfg.compute_type,
            cpu_threads=cfg.cpu_threads,
            download_root=str(resolve_path(cfg.download_root)) if cfg.download_root else None,
        )
        self._hint = ""
        self._blocklist = {self._norm(p) for p in cfg.hallucination_blocklist}
        log.info("Whisper model %s loaded in %.1fs", cfg.model, time.perf_counter() - started)

    @staticmethod
    def _norm(text: str) -> str:
        return re.sub(r"[^\w\s]", "", text.lower()).strip()

    def set_hints(self, words: list[str]) -> None:
        """Bias recognition towards known names (zones, devices, designation).

        Whisper's ``initial_prompt`` acts as preceding context; listing the
        vocabulary of the household noticeably improves names like
        "Hallway Sconce" that a generic model would otherwise misspell.
        """
        unique = list(dict.fromkeys(w.strip() for w in words if w and w.strip()))
        self._hint = ", ".join(unique[:60]) + "." if unique else ""

    def transcribe(self, audio: np.ndarray) -> Transcription:
        started = time.perf_counter()
        samples = audio.astype(np.float32) / 32768.0
        segments, info = self.model.transcribe(
            samples,
            language=self.cfg.language or None,
            beam_size=self.cfg.beam_size,
            vad_filter=True,
            condition_on_previous_text=False,
            initial_prompt=self._hint or None,
            without_timestamps=True,
        )
        kept = []
        for seg in segments:
            if seg.no_speech_prob > self.cfg.no_speech_threshold and seg.avg_logprob < -0.8:
                continue
            kept.append(seg.text.strip())
        text = " ".join(t for t in kept if t).strip()
        if self._norm(text) in self._blocklist:
            text = ""
        return Transcription(
            text=text,
            language=getattr(info, "language", None),
            duration_s=len(samples) / 16000,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
        )
