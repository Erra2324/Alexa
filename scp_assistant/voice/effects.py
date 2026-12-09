"""Optional voice effects for a facility-intercom / terminal sound.

Pure numpy (FFT filtering on the finished sentence), so no extra dependency.
Sentences are short, so whole-buffer FFT is cheaper than a streaming filter.

* ``intercom``: band-limited 300-3400 Hz (telephone/PA band) + soft saturation.
* ``terminal``: intercom + subtle ring modulation and a short metallic comb.
"""

from __future__ import annotations

import numpy as np


def _bandpass(audio: np.ndarray, sr: int, low: float, high: float) -> np.ndarray:
    n = len(audio)
    spectrum = np.fft.rfft(audio)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    # Smooth (raised-cosine) skirts avoid ringing artefacts from a brick-wall mask.
    mask = np.ones_like(freqs)
    width = 120.0
    mask[freqs < low - width] = 0.0
    lo_band = (freqs >= low - width) & (freqs < low)
    mask[lo_band] = 0.5 - 0.5 * np.cos(np.pi * (freqs[lo_band] - (low - width)) / width)
    mask[freqs > high + width] = 0.0
    hi_band = (freqs > high) & (freqs <= high + width)
    mask[hi_band] = 0.5 + 0.5 * np.cos(np.pi * (freqs[hi_band] - high) / width)
    return np.fft.irfft(spectrum * mask, n=n).astype(np.float32)


def apply_effect(audio: np.ndarray, sr: int, effect: str) -> np.ndarray:
    if effect == "none" or audio.size == 0:
        return audio
    out = _bandpass(audio.astype(np.float32), sr, 300.0, 3400.0)
    out = np.tanh(1.8 * out) / np.tanh(1.8)
    if effect == "terminal":
        t = np.arange(len(out)) / sr
        out = 0.82 * out + 0.18 * out * np.sin(2 * np.pi * 55.0 * t)
        delay = int(0.006 * sr)
        if len(out) > delay:
            comb = out.copy()
            comb[delay:] += 0.3 * out[:-delay]
            out = comb
    peak = float(np.max(np.abs(out))) or 1.0
    return (out * (0.9 / peak)).astype(np.float32)
