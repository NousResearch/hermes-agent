"""``hermes awareness``: inspect the change queue the account watchers fill."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict


def _plain(value: object) -> str:
    """One line of printable text: summaries are third-party data (a mail subject), and a control
    character reaching the terminal is an escape sequence its sender gets to run."""
    return " ".join("".join(ch if ch.isprintable() else " " for ch in str(value)).split())


def _queue(args) -> int:
    from awareness.consent import account_labels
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
    labels = account_labels()
    for row in rows:
        title = row.summary.get("subject") or row.summary.get("title") or row.summary.get("text") or ""
        who = row.summary.get("from") or row.summary.get("organizer") or ""
        print(f"{row.received_at}  {labels.get(row.account, row.account)}  {row.kind}  {row.state.value}  "
              f"{_plain(who)}  {_plain(title)}".rstrip())
    accounts = sorted({row.account for row in rows})
    for account in accounts:
        print(f"cursor {account}: {read_cursor(account) or '-'}")
    return 0


def _status(args) -> int:
    from awareness.consent import account_labels
    from awareness.settings import awareness_settings
    from awareness.consent import main_profile_refusal, refused_watches
    from awareness.status import status_report

    if refusal := main_profile_refusal():
        inert = [a.label for a in refused_watches()]
        print(json.dumps({"refused": refusal, "inert": inert}) if args.json
              else refusal + (f" Saved here but not watched: {', '.join(inert)}." if inert else ""))
        return 0
    report = status_report()
    if args.json:
        print(json.dumps({**asdict(report), "accounts": [
            {**asdict(row), "triage_calls": len(row.triage_calls), "wakes": len(row.wakes)} for row in report.accounts]},
            default=str))
        return 0
    settings = awareness_settings()
    from awareness.rationing import daily_limit_line, stepped_in_line

    print(f"{stepped_in_line(report.wakes_today)}.")
    if report.held_by_cap_today:
        print(f"{daily_limit_line(report.held_by_cap_today)}.")
    print(f"Last 24 hours: "
          f"triage calls per tick/day {settings.max_triage_calls_per_tick}/{settings.max_triage_calls_per_day}; "
          f"window {settings.window_minutes} min; quiet hours {report.quiet_hours}; "
          f"digest at {report.digest_at}.")
    if report.people:
        print("Hermes treats these people as important: "
              + "; ".join(f"{p.name} ({p.reason})" if p.reason else p.name for p in report.people) + ".")
    if not report.accounts:
        print("No accounts are watched (hermes connectors watch <account> on).")
        return 0
    header = ("account", "seen", "filtered", "queued", "triage calls", "unsorted", "wakes", "cap holds", "dropped",
              "notices", "cost")
    labels = account_labels()
    table = [header] + [(labels.get(r.account, r.account), str(r.seen), str(r.filtered), str(r.queued), str(len(r.triage_calls)),
                         str(r.over_triage_limit), str(len(r.wakes)), str(r.cap_holds), str(r.dropped),
                         str(r.notices), f"${r.cost_usd:.4f}")
                        for r in report.accounts]
    widths = [max(len(row[i]) for row in table) for i in range(len(header))]
    for row in table:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
    for r in report.accounts:
        line = _NOT_RUNNING_ASIDE if _stands_aside(r.account) else _evidence_line(r)
        print(f"{labels.get(r.account, r.account)}: {line}.")
    print(f"Triage calls: {report.triage_calls}. Wakes: {report.wakes}. Digest cost: ${report.digest_cost_usd:.4f}. "
          f"Come-back notes: ${report.comeback_cost_usd:.4f}. Total model cost: ${report.total_cost_usd:.4f}.")
    print(f"Waiting: {report.waiting}. In the next digest: {report.in_digest}.")
    if report.triage_model:
        print(f"Sorted by {report.triage_model} (auxiliary.awareness).")
    return 0


# A legacy (name-keyed) grant standing aside for the account it names, which the user turned off
# beside it: it reads nothing, so it is never described as checked or watched on a cadence.
_NOT_RUNNING_ASIDE = "not running: you turned off the account it names, so it reads nothing until you watch again"


def _stands_aside(key: str) -> bool:
    from awareness.watch_jobs import stands_aside

    return stands_aside(key)


def _evidence_line(row) -> str:
    """What actually happened for one account; push is claimed only once a change arrived by it."""
    how = {"feed": "checked every few minutes", "checkin": "looked at a few times a day"}.get(row.coverage, "not watched")
    parts = [how, f"last checked {row.last_checked[:16].replace('T', ' ')}" if row.last_checked else "not checked yet"]
    if row.last_received:
        got = f"last change {row.last_received[:16].replace('T', ' ')} by {row.last_received_via}"
        parts.append(got + (f", sorted {row.last_verdict}: {row.last_reason}" if row.last_verdict else ""))
    if row.push == "registered":
        parts.append("Nous Portal notifications set up, none received yet")
    elif row.push == "delivering":
        parts.append("Nous Portal notifications arriving")
    return "; ".join(parts)


_ACTIONS = {"queue": _queue, "status": _status}


def cmd_awareness(args) -> int:
    action = getattr(args, "awareness_action", None) or "queue"
    handler = _ACTIONS.get(action)
    if handler is None:
        print(f"Unknown awareness action: {action}", file=sys.stderr)
        return 2
    return handler(args)
