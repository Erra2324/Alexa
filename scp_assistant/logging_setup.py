"""Application logging and the structured interaction log.

Two separate streams:

* **Application log** (``logs/assistant.log`` + console): diagnostics for the
  operator of the software (warnings, reconnects, stack traces).
* **Interaction log** (``logs/interactions.jsonl``): one JSON object per
  conversational turn (input, tool calls, response, latency). JSON Lines is
  append-only, grep-able and trivially loadable with pandas/jq, which makes it
  the "archive" the persona keeps referring to.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from .config import LoggingConfig, resolve_path

_NOISY_LOGGERS = ("httpx", "httpcore", "websockets", "faster_whisper", "urllib3", "asyncio")


def setup_logging(cfg: LoggingConfig, console_level: str | None = None) -> Path:
    """Configure root logging. Returns the log directory."""
    log_dir = resolve_path(cfg.directory)
    log_dir.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)

    file_handler = RotatingFileHandler(
        log_dir / cfg.app_log_file,
        maxBytes=cfg.max_bytes,
        backupCount=cfg.backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(cfg.level.upper())
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s")
    )
    root.addHandler(file_handler)

    console = logging.StreamHandler(sys.stderr)
    console.setLevel((console_level or "WARNING").upper())
    console.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    root.addHandler(console)

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    return log_dir


class InteractionLogger:
    """Append-only JSONL log of every conversational turn. Never raises."""

    def __init__(self, path: Path, session_id: str) -> None:
        self.path = path
        self.session_id = session_id
        self._lock = threading.Lock()
        self._log = logging.getLogger(__name__)
        path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **fields: Any) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "session": self.session_id,
            "event": event,
            **fields,
        }
        try:
            line = json.dumps(record, ensure_ascii=False, default=str)
            with self._lock, self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception:  # logging must never break a conversation
            self._log.exception("Failed to write interaction log")
