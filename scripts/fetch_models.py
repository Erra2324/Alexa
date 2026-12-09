#!/usr/bin/env python3
"""Download the local voice models (one-time, then everything runs offline).

    python scripts/fetch_models.py                       # defaults from config
    python scripts/fetch_models.py --voice en_US-ryan-high
    python scripts/fetch_models.py --voice de_DE-thorsten-medium --whisper small

Downloads:
  * Piper voice (.onnx + .onnx.json) from the rhasspy/piper-voices repository
    on Hugging Face into models/piper/
  * Whisper model (CTranslate2 format) into the Hugging Face cache
  * openWakeWord pre-trained models (if openwakeword >= 0.6)

Ollama models are pulled with Ollama itself: ``ollama pull qwen2.5:14b``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scp_assistant.config import load_settings, resolve_path  # noqa: E402

VOICE_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
    "{family}/{code}/{name}/{quality}/{voice}{ext}?download=true"
)


def download(url: str, target: Path) -> None:
    import httpx

    tmp = target.with_suffix(target.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        done = 0
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(1 << 16):
                fh.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {target.name}: {done * 100 // total:3d}%", end="", flush=True)
    tmp.replace(target)
    print(f"\r  {target.name}: done      ")


def fetch_piper_voice(voice: str, directory: Path) -> None:
    # e.g. en_GB-northern_english_male-medium -> code=en_GB, name=northern_english_male, quality=medium
    try:
        code, name, quality = voice.split("-")
    except ValueError:
        sys.exit(f"Voice id must look like en_GB-alan-medium, got {voice!r}")
    directory.mkdir(parents=True, exist_ok=True)
    for ext in (".onnx", ".onnx.json"):
        target = directory / f"{voice}{ext}"
        if target.exists() and target.stat().st_size > 0:
            print(f"  {target.name}: present")
            continue
        url = VOICE_URL.format(family=code.split("_")[0], code=code, name=name, quality=quality, voice=voice, ext=ext)
        try:
            download(url, target)
        except Exception as exc:  # noqa: BLE001 - show a readable message, not a traceback
            sys.exit(f"\nDownload failed for {target.name}: {exc}\nURL: {url}\n"
                     "Check the voice id (https://huggingface.co/rhasspy/piper-voices) and your connection.")


def fetch_whisper(model: str) -> None:
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("  faster-whisper not installed; skipping")
        return
    print(f"  loading/downloading Whisper '{model}' ...")
    try:
        WhisperModel(model, device="cpu", compute_type="int8")
    except Exception as exc:  # noqa: BLE001
        print(f"  Whisper download failed: {exc}")
        return
    print("  Whisper: ready")


def fetch_wakeword(models: list[str]) -> None:
    try:
        from scp_assistant.voice.wakeword import ensure_wakeword_models

        ensure_wakeword_models(models)
        print(f"  wake word models: ready ({', '.join(models)})")
    except Exception as exc:  # noqa: BLE001
        print(f"  wake word models: skipped ({exc})")


def main() -> None:
    settings = load_settings()
    default_voice = Path(settings.tts.voice_path).stem.replace(".onnx", "")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--voice", default=default_voice, help=f"Piper voice id (default {default_voice})")
    parser.add_argument("--whisper", default=settings.stt.model, help="Whisper model name")
    parser.add_argument("--skip-whisper", action="store_true")
    parser.add_argument("--skip-wakeword", action="store_true")
    args = parser.parse_args()

    print("[1/3] Piper voice")
    fetch_piper_voice(args.voice, resolve_path("models/piper"))
    if not args.skip_whisper:
        print("[2/3] Whisper")
        fetch_whisper(args.whisper)
    if not args.skip_wakeword:
        print("[3/3] Wake word")
        fetch_wakeword(settings.wakeword.models)
    print("All requested models are available locally.")


if __name__ == "__main__":
    main()
