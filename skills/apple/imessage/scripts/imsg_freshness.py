#!/usr/bin/env python3
"""Label an `imsg` read with where it came from and how old that copy is.

`imsg` reads the local Messages database, which only holds what this Mac (or
the Mac a copied chat.db came from) had synced when it was last written. Pipe
the same NDJSON the answer is built from into this script:

    imsg history --chat-id 42 --limit 20 --json | python3 imsg_freshness.py

It prints one line to quote with the answer. A missing timestamp is reported
as unknown, never guessed, and no wording claims the data is live.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

# macOS ships python3 3.9: no datetime.UTC and no "Z" in fromisoformat.
UTC = timezone.utc  # noqa: UP017

DEFAULT_DB = Path.home() / "Library" / "Messages" / "chat.db"
REFRESH_HINT = (
    "Refresh: open Messages on that Mac, let it sync, then re-run the read "
    "(for a copied chat.db, copy it again)."
)


def _fmt(moment: Optional[datetime]) -> str:
    if moment is None:
        return "unknown"
    return moment.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


def _parse_iso(value: object) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))  # noqa: FURB162
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def newest_message_time(messages: Iterable[dict]) -> Optional[datetime]:
    times = [t for t in (_parse_iso(m.get("created_at")) for m in messages) if t]
    return max(times, default=None)


def database_written_at(db: Path) -> Optional[datetime]:
    # Messages writes through the WAL, so the newer of the two is the last sync.
    mtimes = [p.stat().st_mtime for p in (db, db.with_name(db.name + "-wal")) if p.exists()]
    if not mtimes:
        return None
    return datetime.fromtimestamp(max(mtimes), tz=UTC)


def freshness_label(messages: list[dict], db: Path, stale_after_hours: float,
                    now: Optional[datetime] = None) -> str:
    now = now or datetime.now(UTC)
    written = database_written_at(db)
    newest = newest_message_time(messages)
    source = (f"Source: Messages database {db} on {platform.node() or 'this machine'}; "
              f"database last written {_fmt(written)}; newest message {_fmt(newest)}.")
    if written is None:
        return f"Age unknown: this copy may be missing newer messages. {source} {REFRESH_HINT}"
    age_hours = (now - written).total_seconds() / 3600
    if age_hours > stale_after_hours:
        return (f"Not refreshed since {_fmt(written)} ({age_hours:.0f}h ago): newer messages "
                f"may be missing. {source} {REFRESH_HINT}")
    return f"As of {_fmt(written)}. {source}"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="chat.db the read used")
    parser.add_argument("--stale-after-hours", type=float, default=24.0)
    args = parser.parse_args(argv)
    messages = []
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        rows = row if isinstance(row, list) else [row]
        messages.extend(r for r in rows if isinstance(r, dict))
    print(freshness_label(messages, args.db, args.stale_after_hours))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
