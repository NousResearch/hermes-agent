"""Read-only mission registry: scans the plans root and derives mission views.

The mission protocol is file-first: ``goal.md`` (charter), ``plan.md``
(checkpoints), ``status.md`` (executor journal), ``log.md`` (append-only
history), ``INBOX.md`` (human steering), ``directives/NNNN-*.md`` (evaluator
verdicts) and ``run/`` (``state.json``, ``supervisor.log``, ``SLEEP``/``PAUSE``
flags, ``ESCALATION.md``). This module is the read model behind the gateway's
``/api/missions`` endpoints. It never writes during reads; the two operator
actions (:func:`append_inbox_by_id`, :func:`resolve_escalation_by_id`) append to
INBOX.md and apply the same token-checked resume transition as
``hermes mission resume``. It never touches any ``state.db``.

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
    """Missions scan root: ``HERMES_MISSIONS_ROOT`` or ``~/plans``."""
    override = os.environ.get("HERMES_MISSIONS_ROOT")  # health: allow HX002 -- operator-set missions root override (explicit; the default is profile-scoped)
    if override:
        return Path(override).expanduser()
    return Path.home() / "plans"


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return None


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
    found: list[tuple[Path, str]] = []
    for month_dir in sorted(p for p in base.iterdir() if p.is_dir() and p.name[:2].isdigit()):
        try:
            children = sorted(month_dir.iterdir())
        except OSError:
            continue
        for child in children:
            if not child.is_dir():
                continue
            if (child / "goal.md").exists():
                found.append((child, "protocol"))
            elif (child / "plan.md").exists() and (child / "log.md").exists():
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


def _load_state_raw(mission_dir: Path) -> dict:
    text = _read_text(mission_dir / "run" / "state.json")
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


def _goal_title(mission_dir: Path) -> str | None:
    title = _first_heading(_read_text(mission_dir / "goal.md"))
    if title:
        return title
    return _first_heading(_read_text(mission_dir / "plan.md"))


def _directives(mission_dir: Path) -> list[dict]:
    ddir = mission_dir / "directives"
    if not ddir.is_dir():
        return []
    rows: list[dict] = []
    for path in sorted(ddir.iterdir()):
        match = DIRECTIVE_FILE_RE.match(path.name)
        if not match or not path.is_file():
            continue
        text = _read_text(path) or ""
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


def _log_entries(mission_dir: Path) -> list[dict]:
    text = _read_text(mission_dir / "log.md")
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


def _supervisor_events(mission_dir: Path) -> list[dict]:
    text = _read_text(mission_dir / "run" / "supervisor.log")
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


def _first_log_datetime(mission_dir: Path) -> datetime | None:
    """Earliest log.md entry timestamp (fallback ``started_at`` for legacy missions)."""
    for entry in _log_entries(mission_dir):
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


def _inbox_entries(mission_dir: Path) -> list[dict]:
    text = _read_text(mission_dir / "INBOX.md")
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


def _supervisor_log_tail(mission_dir: Path, limit: int = SUPERVISOR_TAIL_LINES) -> list[str]:
    text = _read_text(mission_dir / "run" / "supervisor.log")
    if not text:
        return []
    lines = text.splitlines()
    return lines[-limit:]


def _escalation(mission_dir: Path) -> dict:
    path = mission_dir / "run" / "ESCALATION.md"
    text = _read_text(path)
    return {"present": path.exists(), "text": text}


def _flag_token(mission_dir: Path, name: str) -> str | None:
    path = mission_dir / "run" / name
    with contextlib.suppress(OSError):
        return path.read_text(encoding="utf-8-sig").strip()
    return None


def _updated_at(mission_dir: Path) -> str | None:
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
    if ddir.is_dir():
        with contextlib.suppress(OSError):
            candidates.extend(p for p in ddir.iterdir() if p.is_file())
    mtimes = []
    for path in candidates:
        with contextlib.suppress(OSError):
            mtimes.append(path.stat().st_mtime)
    if not mtimes:
        with contextlib.suppress(OSError):
            mtimes.append(mission_dir.stat().st_mtime)
    return _iso(max(mtimes)) if mtimes else None


def _last_activity(mission_dir: Path) -> str | None:
    with contextlib.suppress(OSError):
        return _iso((mission_dir / "status.md").stat().st_mtime)
    return _updated_at(mission_dir)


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


def mission_row(mission_dir: Path, kind: str, now: datetime | None = None) -> dict:
    """Derive one list row from a mission directory (read-only)."""
    now = now or _now()
    state = _load_state_raw(mission_dir)
    run = mission_dir / "run"
    flags = [name for name in ("SLEEP", "PAUSE") if (run / name).exists()]
    escalation = _escalation(mission_dir)
    events = _supervisor_events(mission_dir)
    directives = _directives(mission_dir)
    last_verdict = _last_verdict(events, directives)
    if kind == "legacy" and last_verdict is None:
        log_text = _read_text(mission_dir / "log.md") or ""
        if "GOAL_MET" in log_text:
            last_verdict = "GOAL_MET"
    state_name = _derive_state(kind, flags, state, last_verdict, escalation["present"])
    started = _parse_iso(state.get("started_at")) or _first_log_datetime(mission_dir)
    age_seconds = int((now - started).total_seconds()) if started else None
    in_flight = state.get("in_flight") if isinstance(state.get("in_flight"), dict) else None
    evaluator_sessions = state.get("evaluator_sessions")
    return {
        "id": mission_dir.name,
        "name": mission_dir.name,
        "title": _goal_title(mission_dir),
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
        "updated_at": _updated_at(mission_dir),
        "last_activity": _last_activity(mission_dir),
    }


def list_missions(root: Path | str | None = None, now: datetime | None = None) -> list[dict]:
    """List mission rows under the root, most recently updated first."""
    now = now or _now()
    rows = [mission_row(mission_dir, kind, now=now) for mission_dir, kind in mission_dirs(root)]
    rows.sort(key=lambda row: row.get("updated_at") or "", reverse=True)
    return rows


def mission_detail(mission_id: str, root: Path | str | None = None, now: datetime | None = None) -> dict:
    """Detail view of one mission: row fields + goal, state, timeline, log tail, INBOX, escalation, sessions."""
    mission_dir, kind = find_mission_dir(mission_id, root)
    row = mission_row(mission_dir, kind, now=now)
    state = _load_state_raw(mission_dir)
    detail = dict(row)
    detail.update({
        "goal_title": row["title"],
        "goal_excerpt": (_read_text(mission_dir / "goal.md") or "")[:2000] or None,
        "state_json": redact_state(state),
        "timeline": {
            "directives": _directives(mission_dir),
            "log_entries": _log_entries(mission_dir),
            "supervisor_events": _supervisor_events(mission_dir),
        },
        "supervisor_log_tail": _supervisor_log_tail(mission_dir),
        "inbox": _inbox_entries(mission_dir),
        "escalation": _escalation(mission_dir),
        "sessions": {
            "executor": state.get("executor_session"),
            "evaluator": list(state.get("evaluator_sessions") or []) if isinstance(state.get("evaluator_sessions"), list) else [],
        },
    })
    return detail


# --- operator actions (append-only INBOX + token-checked resume) -------------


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


def _apply_operator_transition(mission_dir: Path, updates: dict) -> bool:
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
        disk = _load_state_raw(mission_dir)
        disk.update(updates)
        disk["pending_gen"] = int(disk.get("pending_gen", 0) or 0) + 1
        _write_state_locked(state_file, disk)
    return True


def _clear_flag_if(mission_dir: Path, name: str, token: str | None) -> bool:
    """Release a flag only if it still carries ``token`` (newer pauses stand)."""
    run = mission_dir / "run"
    path = run / name
    if not run.is_dir():
        return False
    with _state_lock(run):
        current = _flag_token(mission_dir, name)
        if current != token:
            return False
        path.unlink(missing_ok=True)
        return True


def append_inbox(mission_dir: Path, text: str) -> dict:
    """Append ``- [YYYY-MM-DD HH:MM] human: <text>`` to INBOX.md (one line)."""
    clean = " ".join(str(text or "").split())
    if not clean:
        raise ValueError("INBOX text must not be empty")
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    line = f"- [{stamp}] human: {clean}"
    inbox = mission_dir / "INBOX.md"
    if inbox.exists():
        current = _read_text(inbox) or ""
        prefix = "" if current.endswith("\n") or not current else "\n"
    else:
        prefix = "# INBOX (human -> mission; executor acknowledges every entry)\n\n"
    with inbox.open("a", encoding="utf-8") as fh:
        fh.write(f"{prefix}{line}\n")
    return {"timestamp": stamp, "text": clean, "line": line}


def resolve_escalation(mission_dir: Path, decision: str, text: str | None = None) -> dict:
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
    entry = append_inbox(mission_dir, f"{label}: {extra}" if extra else label)
    released = False
    if choice == "approve":
        observed_pause = _flag_token(mission_dir, "PAUSE")
        updates: dict[str, Any] = {"last_stop": "acknowledged", "pending_eval": "INBOX"}
        state = _load_state_raw(mission_dir)
        in_flight = state.get("in_flight")
        if isinstance(in_flight, dict) and in_flight.get("token"):
            updates["ack_in_flight"] = in_flight["token"]
        _apply_operator_transition(mission_dir, updates)
        released = _clear_flag_if(mission_dir, "PAUSE", observed_pause)
    return {
        "decision": choice,
        "entry": entry,
        "pause_released": released,
        "paused": (mission_dir / "run" / "PAUSE").exists(),
    }


def append_inbox_by_id(mission_id: str, text: str, root: Path | str | None = None) -> dict:
    mission_dir, _kind = find_mission_dir(mission_id, root)
    return append_inbox(mission_dir, text)


def resolve_escalation_by_id(
    mission_id: str, decision: str, text: str | None = None, root: Path | str | None = None
) -> dict:
    mission_dir, _kind = find_mission_dir(mission_id, root)
    return resolve_escalation(mission_dir, decision, text)
