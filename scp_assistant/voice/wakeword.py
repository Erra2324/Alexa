"""Wake-word detection with openWakeWord (Apache-2.0, runs on CPU via ONNX).

Pre-trained models: ``hey_jarvis``, ``hey_mycroft``, ``hey_rhasspy``,
``alexa``. A custom word ("Archive", "Foundation") can be trained with the
openWakeWord training notebook and configured by path (``models/my_word.onnx``).

ONNX is forced because ``tflite-runtime`` has no macOS wheels. Versions
before 0.6 bundle the models and lack ``inference_framework``/download
helpers; both variants are handled.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..config import WakeWordConfig, resolve_path

log = logging.getLogger(__name__)


def ensure_wakeword_models(names: list[str]) -> None:
    """Download pre-trained models (no-op if bundled or already present)."""
    try:
        from openwakeword import utils
    except ImportError as exc:
        raise RuntimeError("openwakeword is not installed (pip install -r requirements.txt)") from exc
    if hasattr(utils, "download_models"):
        pretrained = [n for n in names if not n.endswith((".onnx", ".tflite"))]
        if pretrained:
            utils.download_models(model_names=pretrained)


class WakeWordDetector:
    def __init__(self, cfg: WakeWordConfig) -> None:
        try:
            from openwakeword.model import Model
        except ImportError as exc:
            raise RuntimeError("openwakeword is not installed (pip install -r requirements.txt)") from exc

        models = [str(resolve_path(m)) if m.endswith((".onnx", ".tflite")) else m for m in cfg.models]
        for m in models:
            if m.endswith((".onnx", ".tflite")) and not Path(m).exists():
                raise RuntimeError(f"Custom wake-word model not found: {m}")
        try:
            ensure_wakeword_models(models)
        except Exception as exc:  # noqa: BLE001 - offline start with cached models still works
            log.warning("Could not download wake-word models (%s); trying cached copies", exc)
        try:
            self.model = Model(wakeword_models=models, inference_framework="onnx")
        except TypeError:
            # openwakeword < 0.6 (e.g. on Linux with Python >= 3.12, where 0.6's
            # tflite dependency has no wheels): other keyword, file paths only.
            self.model = Model(wakeword_model_paths=self._legacy_paths(models))
        self.threshold = cfg.threshold
        log.info("Wake word model(s) loaded: %s (threshold %.2f)", ", ".join(cfg.models), cfg.threshold)

    @staticmethod
    def _legacy_paths(models: list[str]) -> list[str]:
        import openwakeword

        bundled = openwakeword.get_pretrained_model_paths()
        paths = []
        for m in models:
            if m.endswith((".onnx", ".tflite")):
                paths.append(m)
                continue
            match = [p for p in bundled if Path(p).name.startswith(m)]
            if not match:
                raise RuntimeError(f"Pre-trained wake word '{m}' not bundled with this openwakeword version")
            paths.append(match[0])
        return paths

    def process(self, block: np.ndarray) -> tuple[bool, float]:
        """Feed one 80 ms int16 block; returns (detected, best score)."""
        scores = self.model.predict(block)
        best = max(scores.values()) if scores else 0.0
        return best >= self.threshold, float(best)

    def reset(self) -> None:
        """Clear internal buffers so the same utterance cannot trigger twice."""
        self.model.reset()
