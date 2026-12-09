"""Text-to-speech with Piper (local ONNX voices).

Piper is fast on Apple Silicon CPUs (a sentence synthesises in ~50-150 ms)
and its British/neutral male voices suit a clinical archival system.
Recommended voices: ``en_GB-alan-medium`` (default), ``en_US-ryan-high``,
``en_GB-northern_english_male-medium``; German: ``de_DE-thorsten-medium``.

Compatibility: the package was renamed ``piper`` -> ``piper_tts`` (1.9) and the
synthesis API changed in 1.3. Both the current API (``synthesize`` yielding
``AudioChunk``) and the legacy ``synthesize_stream_raw`` are supported.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from ..config import TTSConfig, resolve_path
from .effects import apply_effect

log = logging.getLogger(__name__)


def _import_piper() -> Any:
    try:
        import piper_tts as piper  # piper-tts >= 1.9
    except ImportError:
        try:
            import piper  # piper-tts 1.3 - 1.8
        except ImportError as exc:
            raise RuntimeError("piper-tts is not installed (pip install -r requirements.txt)") from exc
    return piper


class PiperTTS:
    def __init__(self, cfg: TTSConfig) -> None:
        piper = _import_piper()
        model_path = resolve_path(cfg.voice_path)
        if not model_path.exists():
            raise RuntimeError(
                f"Piper voice not found: {model_path}. Run: python scripts/fetch_models.py --voice "
                f"{model_path.stem}"
            )
        if not model_path.with_suffix(model_path.suffix + ".json").exists():
            raise RuntimeError(f"Piper voice config missing: {model_path}.json (download both files)")

        self.cfg = cfg
        started = time.perf_counter()
        self.voice = piper.PiperVoice.load(str(model_path))
        self.sample_rate = int(self.voice.config.sample_rate)
        self._syn_config = None
        if hasattr(piper, "SynthesisConfig"):
            self._syn_config = piper.SynthesisConfig(
                speaker_id=cfg.speaker_id,
                length_scale=cfg.length_scale,
                noise_scale=cfg.noise_scale,
                noise_w_scale=cfg.noise_w_scale,
                volume=cfg.volume,
            )
        log.info("Piper voice %s loaded in %.2fs (%d Hz)", model_path.name, time.perf_counter() - started,
                 self.sample_rate)

    def synthesize(self, text: str) -> np.ndarray:
        """Return float32 mono audio in [-1, 1] at :attr:`sample_rate`."""
        text = text.strip()
        if not text:
            return np.zeros(0, dtype=np.float32)
        if self._syn_config is not None:
            chunks = [c.audio_float_array for c in self.voice.synthesize(text, syn_config=self._syn_config)]
            audio = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, dtype=np.float32)
        else:  # legacy API (< 1.3)
            raw = b"".join(self.voice.synthesize_stream_raw(text, length_scale=self.cfg.length_scale))
            audio = (np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0) * self.cfg.volume
        return apply_effect(audio, self.sample_rate, self.cfg.effect)
