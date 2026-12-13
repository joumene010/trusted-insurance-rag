"""Append-only audit trail (JSON Lines).

One record per question, enough to explain any answer afterwards: prompt
version, model, sources with their revisions, evidence score, guard events and
the decision. The question is stored **masked** only, and records older than
the retention period can be purged (GDPR storage limitation).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def write(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def purge(path: Path, retention_days: int, now: datetime | None = None) -> int:
    """Delete records older than ``retention_days``. Returns how many were removed."""
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=retention_days)
    records = read(path)
    kept = [r for r in records if datetime.fromisoformat(r["timestamp"]) >= cutoff]
    if len(kept) != len(records):
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    return len(records) - len(kept)
