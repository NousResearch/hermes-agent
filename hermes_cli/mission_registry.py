"""Read-only mission registry: scans the plans root and derives mission views.

The mission protocol is file-first: ``goal.md`` (charter), ``plan.md``
(checkpoints), ``status.md`` (executor journal), ``log.md`` (append-only
history), ``INBOX.md`` (human steering), ``directives/NNNN-*.md`` (evaluator
verdicts) and ``run/`` (``state.json``, ``supervisor.log``, ``SLEEP``/``PAUSE``
flags, ``ESCALATION.md``). This module is the read model behind the gateway's
``/api/missions`` endpoints. It is strictly read-only: no writes, no locks, no
mutation helpers (the operator actions live on the interactive chunk branch). It
never touches any ``state.db``.

Discovery mirrors ``hermes mission list``: month dirs (``name[:2].isdigit()``)
then child dirs holding ``goal.md``. A pre-protocol legacy mission directory
(``plan.md`` + ``log.md``, no ``goal.md``) is surfaced with ``kind="legacy"``
so historical missions stay visible; anything else is ignored.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

# Verdicts the evaluator may issue (store.py VERDICTS on feat/mission-cli).
VERDICTS = ("CONTINUE", "REDIRECT", "GOAL_MET", "ESCALATE", "BLOCKED")

DIRECTIVE_FILE_RE = re.compile(r"^(\d{4})-.*\.md$")
SUPERVISOR_LINE_RE = re.compile(r"^\[(?P<ts>[^\]]+)\]\s*(?P<event>[A-Za-z0-9_-]+)\s*\|\s*(?P<detail>.*)$")
LOG_LINE_RE = re.compile(r"^##\s+\[(?P<ts>[^\]]+)\]\s*(?P<action>[A-Za-z0-9_-]+)\s*\|\s*(?P<subject>.*)$")
INBOX_LINE_RE = re.compile(r"^-\s+\[(?P<ts>[^\]]+)\]\s*(?P<rest>.*)$")
INBOX_ROLE_RE = re.compile(r"^(?P<role>[A-Za-z_]+):\s*(?P<text>.*)$")
VERDICT_WORD_RE = re.compile(r"^([A-Z_]+)\b")
VERDICT_HEADER_RE = re.compile(r"^verdict:\s*([A-Za-z_]+)\s*$", re.MULTILINE)
CYCLE_HEADER_RE = re.compile(r"^cycle:\s*(\d+)\s*$", re.MULTILINE)

SUPERVISOR_TAIL_LINES = 100


class MissionNotFound(LookupError):
    """Raised when a mission id does not resolve under the missions root."""


def default_missions_root() -> Path:
    """Missions scan root, profile-scoped.

    ``HERMES_MISSIONS_ROOT`` is an explicit operator override (any scope). Otherwise an
    active named-profile scope resolves ``<profile home>/plans`` so a profile never sees
    another scope's missions; the unscoped/default home keeps the operator's ``~/plans``.
    """
    override = os.environ.get("HERMES_MISSIONS_ROOT")  # health: allow HX002 -- operator-set missions root override (explicit; the default is profile-scoped)
    if override:
        return Path(override).expanduser()
    from hermes_constants import get_hermes_home, named_profile_home

    home = get_hermes_home()
    if named_profile_home(home) is not None:
        return home / "plans"
    return Path.home() / "plans"


MAX_TEXT_BYTES = 2 * 1024 * 1024  # bounded read: 2 MiB cap on any mission text file


def _resolve_under(path: Path, root: Path | None) -> Path | None:
    """``path.resolve()`` when it stays inside ``root.resolve()``; None for a symlink escape."""
    try:
        resolved = path.resolve()
        if root is not None and not resolved.is_relative_to(root.resolve()):
            return None
        return resolved
    except (OSError, RuntimeError, ValueError):
        return None


def _read_text(path: Path, root: Path | None = None, max_bytes: int = MAX_TEXT_BYTES) -> str | None:
    """Bounded UTF-8 read; refuses a path whose target resolves outside ``root``."""
    if _resolve_under(path, root) is None:
        return None
    try:
        with path.open("rb") as fh:
            data = fh.read(max_bytes + 1)
    except OSError:
        return None
    truncated = len(data) > max_bytes
    if truncated:
        data = data[:max_bytes]
    try:
        return data.decode("utf-8-sig", errors="replace" if truncated else "strict")
    except UnicodeDecodeError:
        return None


def _read_tail(path: Path, root: Path | None = None, max_bytes: int = MAX_TEXT_BYTES) -> str | None:
    """Bounded tail read: at most the last ``max_bytes`` of the file (refuses escapes)."""
    if _resolve_under(path, root) is None:
        return None
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            data = fh.read(max_bytes)
    except OSError:
        return None
    return data.decode("utf-8-sig", errors="replace")


def _now() -> datetime:
    return datetime.now()


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).isoformat(timespec="seconds")


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.strip())
    except ValueError:
        return None


# --- discovery ---------------------------------------------------------------


def mission_dirs(root: Path | str | None = None) -> list[tuple[Path, str]]:
    """Return ``(mission_dir, kind)`` pairs under the missions root.

    ``kind`` is ``"protocol"`` (has goal.md) or ``"legacy"`` (plan.md + log.md,
    no goal.md). Non-month dirs and children that look like neither are ignored.
    """
    base = Path(root).expanduser() if root is not None else default_missions_root()
    if not base.is_dir():
        return []
    try:
        base_resolved = base.resolve()
    except (OSError, RuntimeError):
        return []
    found: list[tuple[Path, str]] = []
    for month_dir in sorted(p for p in base.iterdir() if p.is_dir() and p.name[:2].isdigit()):
        if _resolve_under(month_dir, base_resolved) is None:
            continue  # symlinked month dir escaping the missions root
        try:
            children = sorted(month_dir.iterdir())
        except OSError:
            continue
        for child in children:
            if not child.is_dir():
                continue
            if _resolve_under(child, base_resolved) is None:
                continue  # symlinked mission dir escaping the missions root
            if _resolve_under(child / "goal.md", base_resolved) is not None and (child / "goal.md").exists():
                found.append((child, "protocol"))
            elif ((child / "plan.md").exists() and (child / "log.md").exists()
                  and _resolve_under(child / "plan.md", base_resolved) is not None
                  and _resolve_under(child / "log.md", base_resolved) is not None):
                found.append((child, "legacy"))
    return found


def find_mission_dir(mission_id: str, root: Path | str | None = None) -> tuple[Path, str]:
    """Resolve a mission id (directory basename) under the missions root.

    Only exact basenames discovered by :func:`mission_dirs` resolve, so a
    crafted id can never escape the root (path-traversal guard).
    """
    if not isinstance(mission_id, str) or not mission_id or "/" in mission_id or "\\" in mission_id or mission_id in (".", ".."):
        raise MissionNotFound(f"unknown mission: {mission_id!r}")
    for mission_dir, kind in mission_dirs(root):
        if mission_dir.name == mission_id:
            return mission_dir, kind
    raise MissionNotFound(f"unknown mission: {mission_id}")


# --- file parsing ------------------------------------------------------------


def _load_state_raw(mission_dir: Path, root: Path | None = None) -> dict:
    text = _read_text(mission_dir / "run" / "state.json", root)
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def redact_state(value: Any) -> Any:
    """Deep-copy a state object with ephemeral tokens replaced by ``<redacted>``."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if item and key in ("token", "ack_in_flight"):
                out[key] = "<redacted>"
            else:
                out[key] = redact_state(item)
        return out
    if isinstance(value, list):
        return [redact_state(item) for item in value]
    return value


def _first_heading(text: str | None) -> str | None:
    if not text:
        return None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            for sep in (" — ", " - ", ": "):
                if sep in title:
                    title = title.split(sep, 1)[1].strip()
                    break
            return title or None
    return None


def _goal_title(mission_dir: Path, root: Path | None = None) -> str | None:
    title = _first_heading(_read_text(mission_dir / "goal.md", root))
    if title:
        return title
    return _first_heading(_read_text(mission_dir / "plan.md", root))


def _directives(mission_dir: Path, root: Path | None = None) -> list[dict]:
    ddir = mission_dir / "directives"
    if not ddir.is_dir() or _resolve_under(ddir, root) is None:
        return []
    rows: list[dict] = []
    for path in sorted(ddir.iterdir()):
        match = DIRECTIVE_FILE_RE.match(path.name)
        if not match or not path.is_file():
            continue
        text = _read_text(path, root) or ""
        verdict_match = VERDICT_HEADER_RE.search(text)
        cycle_match = CYCLE_HEADER_RE.search(text)
        first_line = text.splitlines()[0].strip() if text.strip() else ""
        title = first_line.lstrip("#").strip()
        for sep in (" — ", " - "):
            if sep in title:
                title = title.split(sep, 1)[1].strip()
                break
        rows.append({
            "number": int(match.group(1)),
            "filename": path.name,
            "title": title or path.stem,
            "verdict": verdict_match.group(1).upper() if verdict_match else None,
            "cycle": int(cycle_match.group(1)) if cycle_match else None,
        })
    rows.sort(key=lambda row: row["number"])
    return rows


def _log_entries(mission_dir: Path, root: Path | None = None) -> list[dict]:
    text = _read_text(mission_dir / "log.md", root)
    if not text:
        return []
    entries: list[dict] = []
    for line in text.splitlines():
        match = LOG_LINE_RE.match(line.strip())
        if match:
            entries.append({
                "timestamp": match.group("ts"),
                "action": match.group("action"),
                "subject": match.group("subject"),
            })
    return entries


def _supervisor_events(mission_dir: Path, root: Path | None = None) -> list[dict]:
    text = _read_text(mission_dir / "run" / "supervisor.log", root)
    if not text:
        return []
    events: list[dict] = []
    for line in text.splitlines():
        match = SUPERVISOR_LINE_RE.match(line.strip())
        if match:
            events.append({
                "timestamp": match.group("ts"),
                "event": match.group("event"),
                "detail": match.group("detail"),
            })
    return events


def _first_log_datetime(mission_dir: Path, root: Path | None = None) -> datetime | None:
    """Earliest log.md entry timestamp (fallback ``started_at`` for legacy missions)."""
    for entry in _log_entries(mission_dir, root):
        try:
            return datetime.strptime(entry["timestamp"].strip(), "%Y-%m-%d %H:%M")
        except ValueError:
            continue
    return None


def _last_verdict(events: list[dict], directives: list[dict]) -> str | None:
    for event in reversed(events):
        if event["event"] != "verdict":
            continue
        word = VERDICT_WORD_RE.match(event["detail"].strip())
        if word:
            return word.group(1)
    for directive in reversed(directives):
        if directive.get("verdict"):
            return directive["verdict"]
    return None


def _inbox_entries(mission_dir: Path, root: Path | None = None) -> list[dict]:
    text = _read_text(mission_dir / "INBOX.md", root)
    if not text:
        return []
    entries: list[dict] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        match = INBOX_LINE_RE.match(line)
        if match:
            rest = match.group("rest").strip()
            role_match = INBOX_ROLE_RE.match(rest)
            role = role_match.group("role") if role_match else None
            body = role_match.group("text").strip() if role_match else rest
            entries.append({"timestamp": match.group("ts"), "role": role, "text": body})
        elif entries and line.strip() and not line.lstrip().startswith("#"):
            # Wrapped continuation of the previous entry (INBOX entries are
            # hand-wrapped across lines).
            entries[-1]["text"] = (entries[-1]["text"] + " " + line.strip()).strip()
    return entries


def _supervisor_log_tail(mission_dir: Path, limit: int = SUPERVISOR_TAIL_LINES,
                         root: Path | None = None) -> list[str]:
    text = _read_tail(mission_dir / "run" / "supervisor.log", root)
    if not text:
        return []
    lines = text.splitlines()
    return lines[-limit:]


def _escalation(mission_dir: Path, root: Path | None = None) -> dict:
    path = mission_dir / "run" / "ESCALATION.md"
    text = _read_text(path, root)
    return {"present": text is not None or (path.exists() and _resolve_under(path, root) is not None), "text": text}


def _flag_token(mission_dir: Path, name: str, root: Path | None = None) -> str | None:
    path = mission_dir / "run" / name
    text = _read_text(path, root, max_bytes=4096)
    return text.strip() if text is not None else None


def _updated_at(mission_dir: Path, root: Path | None = None) -> str | None:
    candidates = [
        mission_dir / "goal.md",
        mission_dir / "plan.md",
        mission_dir / "status.md",
        mission_dir / "log.md",
        mission_dir / "INBOX.md",
        mission_dir / "run" / "state.json",
        mission_dir / "run" / "supervisor.log",
    ]
    ddir = mission_dir / "directives"
    if ddir.is_dir() and _resolve_under(ddir, root) is not None:
        with contextlib.suppress(OSError):
            candidates.extend(p for p in ddir.iterdir() if p.is_file())
    mtimes = []
    for path in candidates:
        if _resolve_under(path, root) is None:
            continue
        with contextlib.suppress(OSError):
            mtimes.append(path.stat().st_mtime)
    if not mtimes:
        with contextlib.suppress(OSError):
            mtimes.append(mission_dir.stat().st_mtime)
    return _iso(max(mtimes)) if mtimes else None


def _last_activity(mission_dir: Path, root: Path | None = None) -> str | None:
    if _resolve_under(mission_dir / "status.md", root) is not None:
        with contextlib.suppress(OSError):
            return _iso((mission_dir / "status.md").stat().st_mtime)
    return _updated_at(mission_dir, root)


# --- row + detail ------------------------------------------------------------


def _derive_state(kind: str, flags: list[str], state: dict, last_verdict: str | None, escalation_present: bool) -> str:
    if kind == "legacy":
        return "completed" if last_verdict == "GOAL_MET" else "unknown"
    if "SLEEP" in flags:
        return "completed" if last_verdict == "GOAL_MET" else "sleeping"
    if "PAUSE" in flags and escalation_present:
        return "escalated"
    if "PAUSE" in flags:
        return "paused"
    if state.get("in_flight"):
        return "running"
    if state.get("pending_eval"):
        return "evaluating"
    return "idle"


def mission_row(mission_dir: Path, kind: str, now: datetime | None = None, root: Path | None = None) -> dict:
    """Derive one list row from a mission directory (read-only)."""
    now = now or _now()
    if root is None:
        # <root>/<month>/<mission> — the mission dir's grandparent is its missions root
        root = mission_dir.parent.parent if mission_dir.parent.name[:2].isdigit() else default_missions_root()
    state = _load_state_raw(mission_dir, root)
    run = mission_dir / "run"
    flags = [name for name in ("SLEEP", "PAUSE")
             if _resolve_under(run / name, root) is not None and (run / name).exists()]
    escalation = _escalation(mission_dir, root)
    events = _supervisor_events(mission_dir, root)
    directives = _directives(mission_dir, root)
    last_verdict = _last_verdict(events, directives)
    if kind == "legacy" and last_verdict is None:
        log_text = _read_text(mission_dir / "log.md", root) or ""
        if "GOAL_MET" in log_text:
            last_verdict = "GOAL_MET"
    state_name = _derive_state(kind, flags, state, last_verdict, escalation["present"])
    started = _parse_iso(state.get("started_at")) or _first_log_datetime(mission_dir, root)
    age_seconds = int((now - started).total_seconds()) if started else None
    in_flight = state.get("in_flight") if isinstance(state.get("in_flight"), dict) else None
    evaluator_sessions = state.get("evaluator_sessions")
    return {
        "id": mission_dir.name,
        "name": mission_dir.name,
        "title": _goal_title(mission_dir, root),
        "kind": kind,
        "state": state_name,
        "cycle": state.get("cycle"),
        "last_verdict": last_verdict,
        "age_seconds": age_seconds,
        "flags": flags,
        "profile": state.get("profile"),
        "evaluator_profile": state.get("evaluator_profile"),
        "executor_session": state.get("executor_session"),
        "evaluator_sessions": list(evaluator_sessions) if isinstance(evaluator_sessions, list) else [],
        "in_flight": (
            {
                "role": in_flight.get("role"),
                "cycle": in_flight.get("cycle"),
                "directive": in_flight.get("directive"),
                "attempt": in_flight.get("attempt"),
            }
            if in_flight
            else None
        ),
        "pending_eval": state.get("pending_eval"),
        "last_directive": state.get("last_directive"),
        "started_at": state.get("started_at"),
        "updated_at": _updated_at(mission_dir, root),
        "last_activity": _last_activity(mission_dir, root),
    }


def list_missions(root: Path | str | None = None, now: datetime | None = None) -> list[dict]:
    """List mission rows under the root, most recently updated first."""
    now = now or _now()
    base = Path(root).expanduser() if root is not None else default_missions_root()
    rows = [mission_row(mission_dir, kind, now=now, root=base) for mission_dir, kind in mission_dirs(base)]
    rows.sort(key=lambda row: row.get("updated_at") or "", reverse=True)
    return rows


def mission_detail(mission_id: str, root: Path | str | None = None, now: datetime | None = None) -> dict:
    """Detail view of one mission: row fields + goal, state, timeline, log tail, INBOX, escalation, sessions."""
    base = Path(root).expanduser() if root is not None else default_missions_root()
    mission_dir, kind = find_mission_dir(mission_id, base)
    row = mission_row(mission_dir, kind, now=now, root=base)
    state = _load_state_raw(mission_dir, base)
    detail = dict(row)
    detail.update({
        "goal_title": row["title"],
        "goal_excerpt": (_read_text(mission_dir / "goal.md", base) or "")[:2000] or None,
        "state_json": redact_state(state),
        "timeline": {
            "directives": _directives(mission_dir, base),
            "log_entries": _log_entries(mission_dir, base),
            "supervisor_events": _supervisor_events(mission_dir, base),
        },
        "supervisor_log_tail": _supervisor_log_tail(mission_dir, root=base),
        "inbox": _inbox_entries(mission_dir, base),
        "escalation": _escalation(mission_dir, base),
        "sessions": {
            "executor": state.get("executor_session"),
            "evaluator": list(state.get("evaluator_sessions") or []) if isinstance(state.get("evaluator_sessions"), list) else [],
        },
    })
    return detail
