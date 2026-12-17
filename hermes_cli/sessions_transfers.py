"""``hermes sessions transfers``: review or export this profile's content-free transfer audit log."""
from __future__ import annotations

import json
import sys


def cmd_transfers(args) -> int:
    from agent.transfer_audit import audit_path, read_events, summarize
    events = read_events()
    output = getattr(args, "output", None)
    if output:
        text = "".join(json.dumps(event, sort_keys=True) + "\n" for event in events)
        if output == "-":
            sys.stdout.write(text)
        else:
            with open(output, "w", encoding="utf-8") as handle:
                handle.write(text)
            print(f"Exported {len(events)} audit event(s) to {output}")
        return 0
    rows = summarize(events)
    if getattr(args, "json", False):
        print(json.dumps(rows, indent=2, sort_keys=True))
        return 0
    if not rows:
        print(f"No transfers recorded for this profile ({audit_path()}).")
        return 0
    for row in rows:
        state = f"transmitted {row['transmitted_at']}" if row["transmitted"] else "NOT transmitted"
        counts = ", ".join(f"{k}={v}" for k, v in sorted(row.get("counts", {}).items()))
        print(f"{row['ts']}  {row.get('destination_class')}  {row.get('decision')}  {state}")
        print(f"    session {row.get('session_id') or '-'}  policy {row.get('policy')}  {counts}")
    return 0


def add_transfers_parser(sessions_subparsers) -> None:
    parser = sessions_subparsers.add_parser(
        "transfers", help="Show what this profile released off the machine (no content recorded)",
        description="Each approved release (for example `export --format trace --upload`) records a "
            "grant before sending and a separate transmitted event once the destination confirms it. "
            "Entries hold counts and categories only, never message text. The log stays local in "
            "<profile>/audit/transfers.jsonl until you delete it. Use -p/--profile for another profile.")
    parser.add_argument("--json", action="store_true", help="One JSON row per grant with its delivery state")
    parser.add_argument("--output", metavar="FILE",
        help="Export this profile's raw audit events as JSONL to FILE (- for stdout)")
