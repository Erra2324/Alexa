"""Archival reports: a tiny local notes store with a Foundation flavour.

"File a report: the dishwasher is leaking" -> stored as REP-0007 in
``data/reports.jsonl``. Everything stays on disk, nothing leaves the machine.
This module doubles as the reference example for writing a self-contained tool
module with its own persistence.
"""

import asyncio
import json
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Optional

from .base import ToolContext, ToolError, ToolRegistry

log = logging.getLogger(__name__)


class ReportStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def _read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def add(self, subject: str, content: str) -> dict[str, Any]:
        with self._lock:
            existing = self._read_all()
            report = {
                "id": f"REP-{len(existing) + 1:04d}",
                "filed": datetime.now().isoformat(timespec="minutes"),
                "subject": subject.strip(),
                "content": content.strip(),
            }
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(report, ensure_ascii=False) + "\n")
            return report

    def search(self, query: str | None, limit: int) -> list[dict[str, Any]]:
        reports = self._read_all()
        if query:
            q = query.lower()
            reports = [r for r in reports if q in r.get("subject", "").lower() or q in r.get("content", "").lower()]
        return reports[-limit:][::-1]


def register(registry: ToolRegistry, ctx: ToolContext) -> None:
    store = ReportStore(ctx.data_dir / "reports.jsonl")

    @registry.tool(description="File a written report/note in the local archive (reminders, observations, to-dos).")
    async def file_report(
        subject: Annotated[str, "Short title"],
        content: Annotated[str, "Full text of the report"],
    ) -> dict[str, Any]:
        if not content.strip():
            raise ToolError("Report content is empty.")
        return await asyncio.to_thread(store.add, subject, content)

    @registry.tool(description="Retrieve recent reports from the local archive, optionally filtered by a search term.")
    async def read_reports(
        query: Annotated[Optional[str], "Search term"] = None,
        limit: Annotated[int, "Maximum number of reports"] = 5,
    ) -> dict[str, Any]:
        reports = await asyncio.to_thread(store.search, query, max(1, min(limit, 20)))
        return {"count": len(reports), "reports": reports}
