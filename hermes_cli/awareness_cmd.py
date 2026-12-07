"""``hermes awareness``: inspect the change queue the account watchers fill."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict


def _queue(args) -> int:
    from awareness.queue import ChangeState, drain_changes, list_changes, read_cursor

    limit = max(1, int(args.limit or 50))
    if args.drain:
        rows = drain_changes(limit=limit)
    else:
        rows = list_changes(None if args.all else ChangeState.new, limit=limit)
    if args.json:
        print(json.dumps([{**asdict(row), "source": row.source.value, "state": row.state.value} for row in rows],
                         ensure_ascii=False, default=str))
        return 0
    if not rows:
        print("No changes drained." if args.drain else "No queued changes.")
        return 0
    for row in rows:
        title = row.summary.get("subject") or row.summary.get("title") or row.summary.get("text") or ""
        who = row.summary.get("from") or row.summary.get("organizer") or ""
        print(f"{row.received_at}  {row.account}  {row.kind}  {row.state.value}  {who}  {title}".rstrip())
    accounts = sorted({row.account for row in rows})
    for account in accounts:
        print(f"cursor {account}: {read_cursor(account) or '-'}")
    return 0


def cmd_awareness(args) -> int:
    action = getattr(args, "awareness_action", None) or "queue"
    if action != "queue":
        print(f"Unknown awareness action: {action}", file=sys.stderr)
        return 2
    return _queue(args)
