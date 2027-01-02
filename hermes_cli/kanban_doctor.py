"""``hermes kanban doctor`` — one read of everything that can freeze the queue.

The embedded dispatcher can stop spawning for reasons that live outside the
board: ``kanban.max_spawn`` left at 0 by a script that died, a pause lease
that never expired, the global ``hermes pause`` sentinel, a gateway that is
not ticking, or an assignee profile that does not exist. The stuck warning is
only a log line, so without this command the first sign is a silent board.

Read-only by default. ``--fix`` applies the cheap, reversible repairs:

* deletes an expired or corrupt pause lease (the dispatcher would too);
* restores ``kanban.max_spawn: 0`` to the last good value the dispatcher saw
  (or removes the override when none was ever seen);
* never promotes triage cards — it only lists them.
"""

from __future__ import annotations

import json
import time
from typing import Any, Optional

# Triage cards older than this get surfaced (never auto-promoted): nothing in
# the dispatcher promotes triage, so they sit there until a human looks.
TRIAGE_STALE_SECONDS = 24 * 3600


def _age_text(seconds: Optional[float]) -> str:
    if seconds is None:
        return "unknown"
    seconds = int(seconds)
    if seconds < 90:
        return f"{seconds}s"
    if seconds < 5400:
        return f"{seconds // 60}m"
    if seconds < 2 * 86400:
        return f"{seconds // 3600}h"
    return f"{seconds // 86400}d"


def _board_counts(slug: str) -> dict:
    """Status counts for one board; missing/unreadable boards report an error."""
    out: dict[str, Any] = {"error": None, "running": 0, "ready": 0, "todo": 0,
                           "triage": 0, "review": 0, "blocked": 0, "done": 0}
    conn = None
    try:
        from hermes_cli import kanban_db as _kb
        from hermes_cli import kanban_db_connect as _kbc
        with _kb.pin_first_board_resolution():
            conn = _kbc.connect(board=slug)
        rows = conn.execute("SELECT status, COUNT(*) AS n FROM tasks GROUP BY status").fetchall()
        for row in rows:
            key = str(row[0] if not hasattr(row, "keys") else row["status"])
            count = int(row[1] if not hasattr(row, "keys") else row["n"])
            if key in out:
                out[key] = count
    except Exception as exc:  # a broken board DB is the doctor's finding, not a crash
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return out


def _stale_triage(slug: str, now: float) -> list[dict]:
    """Triage cards older than TRIAGE_STALE_SECONDS (created_at as the age basis)."""
    out: list[dict] = []
    conn = None
    try:
        from hermes_cli import kanban_db as _kb
        from hermes_cli import kanban_db_connect as _kbc
        with _kb.pin_first_board_resolution():
            conn = _kbc.connect(board=slug)
        cutoff = int(now - TRIAGE_STALE_SECONDS)
        rows = conn.execute(
            "SELECT id, title, assignee, created_at FROM tasks "
            "WHERE status = 'triage' AND created_at IS NOT NULL AND created_at < ? "
            "ORDER BY created_at LIMIT 50",
            (cutoff,),
        ).fetchall()
        for row in rows:
            out.append({
                "board": slug,
                "id": row[0],
                "title": (row[1] or "")[:80],
                "assignee": row[2] or "",
                "age_seconds": int(now - float(row[3] or now)),
            })
    except Exception:
        pass
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return out


def _all_board_slugs() -> list[str]:
    try:
        from hermes_cli import kanban_db as _kb
        boards = _kb.list_boards(include_archived=False)
        slugs = [b.get("slug") or _kb.DEFAULT_BOARD for b in boards if isinstance(b, dict)]
        if slugs:
            return slugs
    except Exception:
        pass
    from hermes_cli import kanban_db as _kb
    return [_kb.DEFAULT_BOARD]


def _config_max_spawn() -> Any:
    try:
        from hermes_cli.config import load_config
        cfg = load_config() or {}
        return (cfg.get("kanban") or {}).get("max_spawn")
    except Exception:
        return None


def _estop_engaged() -> bool:
    try:
        from agent.estop import is_engaged
        return bool(is_engaged())
    except Exception:
        return False


def collect(*, now: Optional[float] = None, board: Optional[str] = None) -> dict:
    """Read every frozen-queue signal into one report dict (no writes)."""
    now = time.time() if now is None else now
    from hermes_cli import kanban_pause as pause

    lease = pause.lease_state(now)
    status = pause.read_status()
    age = pause.status_age_seconds(now)
    max_spawn = _config_max_spawn()
    boards: dict[str, dict] = {}
    stale: list[dict] = []
    slugs = [board] if board else _all_board_slugs()
    for slug in slugs:
        boards[slug] = _board_counts(slug)
        if not board:
            stale.extend(_stale_triage(slug, now))

    ready_total = sum(b.get("ready", 0) for b in boards.values())
    running_total = sum(b.get("running", 0) for b in boards.values())
    bad_ticks = int(status.get("bad_ticks") or 0)
    frozen_cap = max_spawn == 0 and not lease.get("active")
    expired_lease = bool(lease.get("present") and not lease.get("active"))
    ticking = age is not None and age <= max(300.0, float(status.get("interval_seconds") or 180))
    stuck = bool(ready_total and not lease.get("active") and not _estop_engaged()
                 and (bad_ticks >= 6 or frozen_cap or not ticking))

    findings: list[str] = []
    if lease.get("active"):
        findings.append(
            f"paused by lease until {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(lease['until']))} "
            f"({lease['remaining_seconds']}s left; held by {lease.get('by') or 'unknown'}; "
            f"reason: {lease.get('reason') or 'none'})")
    if expired_lease:
        findings.append("pause lease is expired/corrupt and was not yet cleared by the dispatcher")
    if frozen_cap:
        findings.append("kanban.max_spawn is 0 with no pause lease: spawns are disabled and the queue cannot move")
    if _estop_engaged():
        findings.append("global emergency stop (`hermes pause`) is engaged; run `hermes resume`")
    if age is None:
        findings.append("no dispatcher status yet: the embedded dispatcher has not ticked on this install")
    elif not ticking:
        findings.append(f"dispatcher last ticked {_age_text(age)} ago: the gateway dispatcher may be stopped")
    if bad_ticks >= 6:
        findings.append(f"dispatcher reported the ready queue stuck for {bad_ticks} consecutive ticks")
    if stale:
        findings.append(f"{len(stale)} triage card(s) older than 24h: nothing promotes triage automatically")
    if not findings:
        findings.append("no frozen-queue signal")

    return {
        "healthy": not (stuck or expired_lease or _estop_engaged()),
        "stuck": stuck,
        "max_spawn": max_spawn,
        "last_good_max_spawn": status.get("last_good_max_spawn"),
        "pause_lease": lease,
        "estop": _estop_engaged(),
        "dispatcher": {
            "last_tick_age_seconds": age,
            "ticking": ticking,
            "bad_ticks": bad_ticks,
            "paused_by_lease": bool(status.get("paused_by_lease")),
            "pid": status.get("dispatcher_pid"),
        },
        "boards": boards,
        "ready_total": ready_total,
        "running_total": running_total,
        "triage_stale": stale,
        "findings": findings,
    }


def apply_fixes(report: dict) -> list[str]:
    """Apply the reversible repairs the report calls for; returns what changed."""
    from hermes_cli import kanban_pause as pause

    done: list[str] = []
    lease = report.get("pause_lease") or {}
    if lease.get("present") and not lease.get("active"):
        if pause.release_lease():
            done.append("cleared the expired/corrupt pause lease")
    if report.get("max_spawn") == 0 and not lease.get("active"):
        try:
            text = pause.recover_max_spawn(report.get("last_good_max_spawn"))
        except Exception as exc:
            done.append(f"could not restore kanban.max_spawn: {type(exc).__name__}: {exc}")
        else:
            done.append(f"restored {text} (was 0)")
    if report.get("estop"):
        done.append("the global pause (`hermes resume`) needs a human; not touched")
    return done


def render(report: dict) -> str:
    """Plain-text report for the terminal."""
    lines: list[str] = []
    state = "STUCK" if report["stuck"] else ("OK" if report["healthy"] else "ATTENTION")
    lines.append(f"kanban doctor: {state}")
    lines.append(f"  kanban.max_spawn: {report['max_spawn']!r} (last good seen: {report['last_good_max_spawn']!r})")
    lease = report["pause_lease"]
    if lease.get("active"):
        lines.append(
            f"  pause lease: ACTIVE until {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(lease['until']))} "
            f"({lease['remaining_seconds']}s left, by {lease.get('by') or '?'}: {lease.get('reason') or ''})")
    elif lease.get("present"):
        lines.append("  pause lease: EXPIRED/CORRUPT (the dispatcher clears it on its next tick)")
    else:
        lines.append("  pause lease: none")
    lines.append(f"  global pause (hermes pause): {'ENGAGED' if report['estop'] else 'off'}")
    disp = report["dispatcher"]
    age = disp["last_tick_age_seconds"]
    lines.append(
        f"  dispatcher: last tick {_age_text(age)} ago"
        + ("" if age is not None else "")
        + f", ticking={'yes' if disp['ticking'] else 'no'}, bad_ticks={disp['bad_ticks']}"
        + (f", pid={disp['pid']}" if disp["pid"] else ""))
    lines.append("")
    lines.append("  board                 running  ready   todo  triage  review  blocked")
    for slug, counts in report["boards"].items():
        if counts.get("error"):
            lines.append(f"  {slug:<20}  ERROR: {counts['error']}")
            continue
        lines.append(
            f"  {slug:<20}  {counts['running']:>7}  {counts['ready']:>5}  {counts['todo']:>5}  "
            f"{counts['triage']:>6}  {counts['review']:>6}  {counts['blocked']:>7}")
    if report["triage_stale"]:
        lines.append("")
        lines.append("  triage cards older than 24h (nothing promotes them automatically):")
        for t in report["triage_stale"]:
            lines.append(f"    [{t['board']}] {t['id']}  {_age_text(t['age_seconds'])}  {t['title']}")
    lines.append("")
    lines.append("  findings:")
    for f in report["findings"]:
        lines.append(f"    - {f}")
    lines.append("")
    lines.append("  fix: hermes kanban doctor --fix   (clears an expired lease; restores a frozen max_spawn)")
    return "\n".join(lines)


def doctor_command(args: Any) -> int:
    """CLI entry for ``hermes kanban doctor [--fix] [--json]``."""
    board = getattr(args, "board", None)
    report = collect(board=board)
    fix_applied: list[str] = []
    if getattr(args, "fix", False):
        fix_applied = apply_fixes(report)
        report = collect(board=board)
    if getattr(args, "json", False):
        payload = dict(report)
        payload["fix_applied"] = fix_applied
        print(json.dumps(payload, indent=1, ensure_ascii=False, default=str))
    else:
        print(render(report))
        if fix_applied:
            print("\n  fixed:" if len(fix_applied) > 1 else "\n  fixed:")
            for item in fix_applied:
                print(f"    - {item}")
    return 1 if (report["stuck"] and not getattr(args, "fix", False)) else 0
