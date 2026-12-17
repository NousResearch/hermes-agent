"""``hermes sources`` — remember which sources solved a repeated task."""

from __future__ import annotations

import json
import sys
from datetime import datetime


def _when(ts) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d") if ts else "never"


def _row(s) -> dict:
    return {"source": s.source, "verdict": s.verdict, "score": round(s.score, 3),
            "verified": s.verified, "wrong": s.wrong, "unavailable": s.unavailable,
            "last_verified": s.last_verified, "notes": s.notes}


def _cmd_suggest(args) -> int:
    from agent import source_history as sh

    rows = sh.standings(args.task)
    best = next((s for s in rows if s.verdict == "reliable"), None)
    if args.json:
        print(json.dumps({"task": sh.normalize_task(args.task),
                          "suggested": best.source if best else None,
                          "sources": [_row(s) for s in rows]}))
        return 0
    if best:
        print(f"Start from: {best.source}  (verified {best.verified}x, last {_when(best.last_verified)})")
    else:
        print("No source has held up for this task yet.")
    for s in rows:
        if s is best:
            continue
        detail = f"verified {s.verified}, wrong {s.wrong}, unavailable {s.unavailable}"
        print(f"  {s.verdict:<11} {s.source}  ({detail})")
    return 0


def _cmd_record(args) -> int:
    from agent import source_history as sh

    if rule := sh.revoked_rule_for(args.source):
        print(f"'{args.source}' is revoked ({rule}); restore it before recording outcomes.", file=sys.stderr)
        return 1
    sh.record(args.task, args.source, args.outcome, args.note or "")
    print(f"Recorded {args.outcome}: {sh.normalize_source(args.source)} for '{sh.normalize_task(args.task)}'")
    return 0


def _cmd_revoke(args) -> int:
    from agent import source_history as sh

    key = sh.revoke(args.source, args.note or "")
    print(f"Revoked {key}: never suggested, and web tools refuse it.")
    return 0


def _cmd_restore(args) -> int:
    from agent import source_history as sh

    if sh.restore(args.source):
        print(f"Restored {sh.normalize_source(args.source)}.")
        return 0
    print(f"{args.source} was not revoked.", file=sys.stderr)
    return 1


def _cmd_revoked(_args) -> int:
    from agent import source_history as sh

    for source in sorted(sh.revoked_sources()):
        print(source)
    return 0


def build_sources_parser(subparsers) -> None:
    """Attach the ``sources`` subcommand to ``subparsers``."""
    parser = subparsers.add_parser(
        "sources", help="Remember which sources solved a repeated task",
        description="Record which source a verified result came from, correct a source that gave "
                    "wrong or obsolete material, and get a suggested starting source next time. "
                    "Old evidence fades; a timeout alone never marks a source as bad.")
    sub = parser.add_subparsers(dest="sources_command", required=True)

    p = sub.add_parser("suggest", help="Suggest where to start for a task")
    p.add_argument("task")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=lambda a: sys.exit(_cmd_suggest(a)))

    p = sub.add_parser("record", help="Record a verified, wrong or unavailable outcome")
    p.add_argument("task")
    p.add_argument("source")
    p.add_argument("--outcome", required=True, choices=("verified", "wrong", "unavailable"))
    p.add_argument("--note")
    p.set_defaults(func=lambda a: sys.exit(_cmd_record(a)))

    p = sub.add_parser("revoke", help="Never suggest or access a source again")
    p.add_argument("source")
    p.add_argument("--note")
    p.set_defaults(func=lambda a: sys.exit(_cmd_revoke(a)))

    p = sub.add_parser("restore", help="Undo a revocation")
    p.add_argument("source")
    p.set_defaults(func=lambda a: sys.exit(_cmd_restore(a)))

    p = sub.add_parser("revoked", help="List revoked sources")
    p.set_defaults(func=lambda a: sys.exit(_cmd_revoked(a)))
