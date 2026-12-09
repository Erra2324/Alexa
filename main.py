#!/usr/bin/env python3
"""Entry point for the SCP Foundation-style local assistant.

Examples:
    python main.py                      # mode from config (default: text)
    python main.py --mode wakeword      # voice, activated by wake word
    python main.py --mode push_to_talk  # voice, press Enter to talk
    python main.py --speak              # text input, spoken replies
    python main.py --model qwen2.5:7b   # override the model for this run
    python main.py --check              # component diagnostics
    python main.py --say "Test."        # speak one line through Piper
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from scp_assistant.config import ConfigError, Settings, load_settings
from scp_assistant.logging_setup import setup_logging

log = logging.getLogger("scp_assistant")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local SCP Foundation-style AI assistant")
    parser.add_argument("--config", help="Path to config YAML (default: config/config.yaml)")
    parser.add_argument("--env-file", help="Path to .env file (default: ./.env)")
    parser.add_argument("--mode", choices=["text", "push_to_talk", "wakeword", "continuous"])
    parser.add_argument("--model", help="Override the primary LLM model")
    parser.add_argument("--profile", help="Override the personality profile")
    parser.add_argument("--speak", action="store_true", help="Text mode: also speak replies")
    parser.add_argument("--no-warmup", action="store_true", help="Skip model warm-up")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show INFO logs on the console")
    parser.add_argument("--check", action="store_true", help="Run component diagnostics and exit")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    parser.add_argument("--say", metavar="TEXT", help="Speak TEXT with the configured voice and exit")
    return parser.parse_args(argv)


def apply_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    if args.mode:
        settings.assistant.mode = args.mode
    if args.model:
        settings.llm.model = args.model
    if args.profile:
        settings.personality.profile = args.profile
    return settings


async def say_once(settings: Settings, text: str) -> None:
    from scp_assistant.voice.audio import AudioPlayer
    from scp_assistant.voice.speaker import Speaker
    from scp_assistant.voice.tts import PiperTTS

    tts = await asyncio.to_thread(PiperTTS, settings.tts)
    await Speaker(tts, AudioPlayer(settings.audio.output_device), language=settings.stt.language or "en").say(text)


async def run_assistant(settings: Settings, args: argparse.Namespace) -> None:
    from scp_assistant.app import AssistantApp

    app = AssistantApp(settings)
    try:
        if settings.assistant.mode != "text" or args.speak:
            print("Loading cognitive core and establishing facility link...", flush=True)
        await app.start(warmup=not args.no_warmup)
        if settings.assistant.mode == "text":
            from scp_assistant.interfaces.text_cli import run_text

            await run_text(app, speak=args.speak)
        else:
            from scp_assistant.interfaces.voice_loop import VoiceInterface

            await VoiceInterface(app, settings.assistant.mode).run()
    finally:
        await app.shutdown()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        settings = apply_overrides(load_settings(args.config, args.env_file), args)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    setup_logging(settings.logging, console_level="INFO" if args.verbose else "WARNING")

    if args.list_devices:
        from scp_assistant.voice.audio import list_devices

        print(list_devices())
        return 0
    if args.check:
        from scp_assistant.diagnostics import run as run_check

        return run_check(settings)

    try:
        if args.say:
            asyncio.run(say_once(settings, args.say))
        else:
            asyncio.run(run_assistant(settings, args))
    except KeyboardInterrupt:
        print("\nSession terminated by operator.")
    except RuntimeError as exc:  # missing optional dependency / model file
        log.error("%s", exc)
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
