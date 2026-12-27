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
import uuid
import subprocess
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


class MissionSessionNotFound(LookupError):
    """Raised when a session id is not one of the mission's recorded sessions."""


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
        "pause_token": _flag_token(mission_dir, "PAUSE", base) if (mission_dir / "run" / "PAUSE").exists() else None,
        "sessions": {
            "executor": state.get("executor_session"),
            "evaluator": list(state.get("evaluator_sessions") or []) if isinstance(state.get("evaluator_sessions"), list) else [],
        },
    })
    return detail


# --- mission-scoped session read (read-only; persistence assembly) -----------


def _open_profile_reader(profile: str):
    """A read-only persistence handle for *profile* (never creates or migrates a store)."""
    from persistence_assembly import open_persistence_reader

    return open_persistence_reader(profile)


def _mission_session_pairs(state: dict) -> list[tuple[str, str]]:
    """``(role, session_id)`` pairs recorded in state.json: executor first, then evaluators."""
    pairs: list[tuple[str, str]] = []
    executor = state.get("executor_session")
    if isinstance(executor, str) and executor:
        pairs.append(("executor", executor))
    evaluators = state.get("evaluator_sessions")
    if isinstance(evaluators, list):
        for sid in evaluators:
            if isinstance(sid, str) and sid and all(sid != known for _role, known in pairs):
                pairs.append(("evaluator", sid))
    return pairs


def _mission_profiles(state: dict) -> tuple[str, str]:
    profile = state.get("profile")
    evaluator_profile = state.get("evaluator_profile")
    return (
        profile if isinstance(profile, str) and profile else "default",
        evaluator_profile if isinstance(evaluator_profile, str) and evaluator_profile else "mission-evaluator",
    )


def _session_row(profile: str, role: str, session_id: str) -> dict:
    """One mission session row (read-only): title/provenance/source/archived from the profile store."""
    row: dict[str, Any] = {
        "session_id": session_id,
        "role": role,
        "profile": profile,
        "found": False,
        "title": None,
        "title_source": None,
        "source": None,
        "archived": None,
        "auto_archived": None,
        "created_at": None,
        "ended_at": None,
        "message_count": None,
    }
    try:
        with _open_profile_reader(profile) as store:
            record = store.sessions.get(session_id)
    except Exception:  # health: allow BLE001 -- read-only profile store: any failure yields an unfound row, never an error
        return row
    if record is None:
        return row
    row.update({
        "found": True,
        "title": record.title,
        "title_source": record.title_source.value if record.title_source is not None else None,
        "source": record.source,
        "archived": bool(record.archived),
        "auto_archived": bool(record.auto_archived),
        "created_at": _iso(record.started_at),
        "ended_at": _iso(record.ended_at) if record.ended_at is not None else None,
        "message_count": record.message_count,
    })
    return row


def mission_sessions(mission_id: str, root: Path | str | None = None) -> dict:
    """Mission-scoped sessions: executor + evaluator ids from state.json, rows read read-only."""
    base = _base_root(root)
    mission_dir, _kind = find_mission_dir(mission_id, base)
    state = _load_state_raw(mission_dir, base)
    executor_profile, evaluator_profile = _mission_profiles(state)
    rows = [
        _session_row(executor_profile if role == "executor" else evaluator_profile, role, session_id)
        for role, session_id in _mission_session_pairs(state)
    ]
    return {"mission_id": mission_id, "sessions": rows}


def mission_session_messages(mission_id: str, session_id: str, root: Path | str | None = None) -> dict:
    """Read-only transcript of one mission session (replay projection via the profile store)."""
    base = _base_root(root)
    mission_dir, _kind = find_mission_dir(mission_id, base)
    state = _load_state_raw(mission_dir, base)
    pairs = _mission_session_pairs(state)
    match = next(((role, sid) for role, sid in pairs if sid == session_id), None)
    if match is None:
        raise MissionSessionNotFound(
            f"session {session_id!r} is not recorded for mission {mission_id!r}"
        )
    role = match[0]
    executor_profile, evaluator_profile = _mission_profiles(state)
    profile = executor_profile if role == "executor" else evaluator_profile
    messages: list[dict] = []
    found = False
    try:
        with _open_profile_reader(profile) as store:
            record = store.sessions.get(session_id)
            if record is not None:
                found = True
                for message in store.messages.read_conversation(session_id):
                    wire = message.as_openai_message()
                    messages.append({"role": wire.get("role"), "content": wire.get("content")})
    except Exception:  # health: allow BLE001 -- read-only transcript: a store failure yields an empty unfound transcript
        found = False
    return {
        "mission_id": mission_id,
        "session_id": session_id,
        "role": role,
        "profile": profile,
        "found": found,
        "messages": messages,
        "count": len(messages),
    }


# --- operator actions (append-only INBOX + token-checked resume) -------------


def _base_root(root: Path | str | None) -> Path:
    return Path(root).expanduser() if root is not None else default_missions_root()


def _require_under(path: Path, root: Path | None) -> None:
    """Refuse a write whose target resolves outside ``root`` (symlink containment)."""
    if root is not None and _resolve_under(path, root) is None:
        raise ValueError("path escapes the missions root")


@contextlib.contextmanager
def _state_lock(run_dir: Path):
    """Hold run/state.lock exclusively (same lock file as MissionStore)."""
    import fcntl

    with (run_dir / "state.lock").open("w", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _write_state_locked(state_file: Path, state: dict) -> None:
    tmp = state_file.with_name(state_file.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, state_file)


def _apply_operator_transition(mission_dir: Path, updates: dict, root: Path | None = None) -> bool:
    """Bump pending_gen and apply ``updates`` to run/state.json under the lock.

    Mirrors MissionStore.set_operator_transition (hermes mission resume): the
    generation bump makes a supervisor's in-flight resolution of an OLDER
    pending request a no-op.
    """
    run = mission_dir / "run"
    state_file = run / "state.json"
    if not state_file.exists():
        return False
    with _state_lock(run):
        disk = _load_state_raw(mission_dir, root)
        disk.update(updates)
        disk["pending_gen"] = int(disk.get("pending_gen", 0) or 0) + 1
        _write_state_locked(state_file, disk)
    return True


def _clear_flag_if(mission_dir: Path, name: str, token: str | None, root: Path | None = None) -> bool:
    """Release a flag only if it still carries ``token`` (newer pauses stand)."""
    run = mission_dir / "run"
    path = run / name
    if not run.is_dir():
        return False
    with _state_lock(run):
        current = _flag_token(mission_dir, name, root)
        if current != token:
            return False
        path.unlink(missing_ok=True)
        return True


def append_inbox(mission_dir: Path, text: str, root: Path | None = None) -> dict:
    """Append ``- [YYYY-MM-DD HH:MM] human: <text>`` to INBOX.md (one line)."""
    clean = " ".join(str(text or "").split())
    if not clean:
        raise ValueError("INBOX text must not be empty")
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    line = f"- [{stamp}] human: {clean}"
    inbox = mission_dir / "INBOX.md"
    _require_under(inbox, root)
    if inbox.exists():
        current = _read_text(inbox, root) or ""
        prefix = "" if current.endswith("\n") or not current else "\n"
    else:
        prefix = "# INBOX (human -> mission; executor acknowledges every entry)\n\n"
    with inbox.open("a", encoding="utf-8") as fh:
        fh.write(f"{prefix}{line}\n")
    return {"timestamp": stamp, "text": clean, "line": line}


def resolve_escalation(mission_dir: Path, decision: str, text: str | None = None, root: Path | None = None) -> dict:
    """Approve or deny an escalation: append the INBOX answer; approve resumes.

    Approve mirrors ``hermes mission resume``: observe the PAUSE flag token,
    apply ``last_stop=acknowledged`` + ``pending_eval=INBOX`` (+
    ``ack_in_flight`` = the unresolved execution token) with a pending_gen
    bump, then release PAUSE only if it still carries the observed token.
    Deny appends the denial and leaves PAUSE set for the human.
    """
    choice = (decision or "").strip().lower()
    if choice not in ("approve", "deny"):
        raise ValueError("decision must be 'approve' or 'deny'")
    label = "APPROVED escalation" if choice == "approve" else "DENIED escalation"
    extra = " ".join(str(text or "").split())
    entry = append_inbox(mission_dir, f"{label}: {extra}" if extra else label, root)
    released = False
    if choice == "approve":
        observed_pause = _flag_token(mission_dir, "PAUSE", root)
        updates: dict[str, Any] = {"last_stop": "acknowledged", "pending_eval": "INBOX"}
        state = _load_state_raw(mission_dir, root)
        in_flight = state.get("in_flight")
        if isinstance(in_flight, dict) and in_flight.get("token"):
            updates["ack_in_flight"] = in_flight["token"]
        _apply_operator_transition(mission_dir, updates, root)
        released = _clear_flag_if(mission_dir, "PAUSE", observed_pause, root)
    return {
        "decision": choice,
        "entry": entry,
        "pause_released": released,
        "paused": (mission_dir / "run" / "PAUSE").exists(),
    }


def append_inbox_by_id(mission_id: str, text: str, root: Path | str | None = None) -> dict:
    base = _base_root(root)
    mission_dir, _kind = find_mission_dir(mission_id, base)
    return append_inbox(mission_dir, text, base)


def resolve_escalation_by_id(
    mission_id: str, decision: str, text: str | None = None, root: Path | str | None = None
) -> dict:
    base = _base_root(root)
    mission_dir, _kind = find_mission_dir(mission_id, base)
    return resolve_escalation(mission_dir, decision, text, base)


# --- operator controls (pause / resume / sleep / wake / start) ---------------

GOAL_PLACEHOLDER_MARKERS = (
    "<hard rules the executor must never break>",
    "<each objectively checkable>",
    "<usually: all acceptance criteria pass>",
)


class MissionControlUnavailable(RuntimeError):
    """Raised when a control needs the mission runtime (hermes_cli.mission) this build lacks."""


def goal_is_unfilled(mission_dir: Path, root: Path | None = None) -> bool:
    """True when goal.md is missing or still carries an init placeholder (store.goal_is_unfilled)."""
    text = _read_text(mission_dir / "goal.md", root)
    if text is None:
        return True
    return any(marker in text for marker in GOAL_PLACEHOLDER_MARKERS)


def _set_flag_locked(mission_dir: Path, name: str, token: str = "", root: Path | None = None) -> None:
    """Write a flag file under the state lock (same locking as MissionStore.set_flag_locked)."""
    run = mission_dir / "run"
    run.mkdir(parents=True, exist_ok=True)
    flag = run / name
    _require_under(flag, root)
    with _state_lock(run):
        flag.write_text(token, encoding="utf-8")


def _spine_record(mission_dir: Path, root: Path | None = None) -> dict | None:
    text = _read_text(mission_dir / "run" / "spine.json", root)
    if not text:
        return None
    try:
        record = json.loads(text)
    except ValueError:
        return None
    return record if isinstance(record, dict) else None


def _pidfile_entry(mission_dir: Path, root: Path | None = None) -> dict | None:
    text = _read_text(mission_dir / "run" / "pid", root)
    if not text:
        return None
    try:
        entry = json.loads(text)
    except ValueError:
        return None
    return entry if isinstance(entry, dict) else None


def _pid_alive(pid: Any) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    import psutil

    return bool(psutil.pid_exists(pid))


def spine_is_live(mission_dir: Path, root: Path | None = None) -> bool:
    """Best-effort liveness for the recorded spine (daemon pid / tmux session / systemd unit)."""
    record = _spine_record(mission_dir, root) or {}
    spine = record.get("spine")
    if spine == "daemon":
        entry = _pidfile_entry(mission_dir, root) or {}
        return _pid_alive(entry.get("pid"))
    handle = str(record.get("handle") or "")
    if not handle:
        return False
    try:
        if spine == "tmux":
            proc = subprocess.run(
                ["tmux", "has-session", "-t", handle], capture_output=True, check=False, timeout=10
            )
            return proc.returncode == 0
        if spine == "systemd":
            proc = subprocess.run(
                ["systemctl", "--user", "is-active", handle], capture_output=True, text=True, check=False, timeout=10
            )
            return proc.stdout.strip() == "active"
    except OSError:
        return False
    return False


def _mission_runtime():
    try:
        from hermes_cli.mission import spines
        from hermes_cli.mission.store import MissionStore
    except ImportError as exc:
        raise MissionControlUnavailable(
            "missions are not available in this build (hermes mission CLI missing)"
        ) from exc
    return MissionStore, spines


def pause_mission(mission_dir: Path, root: Path | None = None) -> dict:
    """Set the PAUSE flag with a fresh locked identity token (same as `hermes mission pause`)."""
    token = uuid.uuid4().hex
    _set_flag_locked(mission_dir, "PAUSE", token, root)
    return {"paused": True, "token": token}


def resume_mission(mission_dir: Path, token: str | None, root: Path | None = None) -> dict:
    """Token-checked release of PAUSE (same rule as `hermes mission resume`).

    The caller must present the token currently carried by run/PAUSE; a missing
    or mismatched token is refused (ValueError) and nothing is written.
    """
    observed = _flag_token(mission_dir, "PAUSE", root)
    if observed is None:
        raise ValueError("mission is not paused")
    presented = (token or "").strip()
    if not presented or presented != observed:
        raise ValueError("resume token does not match the current PAUSE flag")
    updates: dict[str, Any] = {"last_stop": "acknowledged", "pending_eval": "INBOX"}
    state = _load_state_raw(mission_dir, root)
    in_flight = state.get("in_flight")
    if isinstance(in_flight, dict) and in_flight.get("token"):
        updates["ack_in_flight"] = in_flight["token"]
    _apply_operator_transition(mission_dir, updates, root)
    released = _clear_flag_if(mission_dir, "PAUSE", observed, root)
    return {"resumed": released, "paused": (mission_dir / "run" / "PAUSE").exists()}


def sleep_mission(mission_dir: Path, root: Path | None = None) -> dict:
    """Set the SLEEP flag (same as `hermes mission sleep`): the supervisor exits at the next boundary."""
    _set_flag_locked(mission_dir, "SLEEP", "", root)
    return {"sleeping": True}


def wake_mission(mission_dir: Path) -> dict:
    """Clear SLEEP and restart the recorded spine (same as `hermes mission wake`)."""
    MissionStore, spines = _mission_runtime()
    store = MissionStore(mission_dir)
    store.clear_flag("SLEEP")
    record = spines.spine_record(store)
    if record and record.get("spine") == "systemd":
        handle = spines.start_systemd(store, record.get("extra", []))
        return {"woke": True, "spine": "systemd", "handle": handle}
    if record and record.get("spine") == "tmux":
        name = spines.start_tmux(store, record.get("extra", []))
        return {"woke": True, "spine": "tmux", "handle": name}
    if record and record.get("spine") == "daemon":
        pid = spines.start_daemon(store, record.get("extra", []))
        return {"woke": True, "spine": "daemon", "pid": pid}
    return {"woke": False, "sleep_cleared": True, "detail": "no recorded spine to restart"}


def start_mission(mission_dir: Path, spine: str | None = None, root: Path | None = None) -> dict:
    """Start a stopped mission (same refusal rules as `hermes mission start`)."""
    if goal_is_unfilled(mission_dir, root):
        raise ValueError("goal.md is unfilled: complete the goal before starting")
    if spine_is_live(mission_dir, root):
        raise ValueError("a spine is already live for this mission")
    MissionStore, spines = _mission_runtime()
    store = MissionStore(mission_dir)
    state = store.load_state()
    chosen = spine or (state.get("spine") if isinstance(state, dict) else None) or "daemon"
    store.clear_flag("SLEEP")
    if chosen == "systemd":
        handle = spines.start_systemd(store, [])
        return {"started": True, "spine": "systemd", "handle": handle}
    if chosen == "tmux":
        name = spines.start_tmux(store, [])
        return {"started": True, "spine": "tmux", "handle": name}
    pid = spines.start_daemon(store, [])
    return {"started": True, "spine": "daemon", "pid": pid}


def pause_mission_by_id(mission_id: str, root: Path | str | None = None) -> dict:
    base = _base_root(root)
    mission_dir, _kind = find_mission_dir(mission_id, base)
    return pause_mission(mission_dir, base)


def resume_mission_by_id(mission_id: str, token: str | None, root: Path | str | None = None) -> dict:
    base = _base_root(root)
    mission_dir, _kind = find_mission_dir(mission_id, base)
    return resume_mission(mission_dir, token, base)


def sleep_mission_by_id(mission_id: str, root: Path | str | None = None) -> dict:
    base = _base_root(root)
    mission_dir, _kind = find_mission_dir(mission_id, base)
    return sleep_mission(mission_dir, base)


def wake_mission_by_id(mission_id: str, root: Path | str | None = None) -> dict:
    base = _base_root(root)
    mission_dir, _kind = find_mission_dir(mission_id, base)
    return wake_mission(mission_dir)


def start_mission_by_id(mission_id: str, spine: str | None = None, root: Path | str | None = None) -> dict:
    base = _base_root(root)
    mission_dir, _kind = find_mission_dir(mission_id, base)
    return start_mission(mission_dir, spine, base)
