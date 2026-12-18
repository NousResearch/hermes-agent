"""What a person said about a decision-model pass, and which classes it held.

``/gate wrong <id>`` says the model passed a command a person would not have: the pattern classes
that record carried are then *held* in the session that issued the command, so the model may keep
scoring (the log record still carries what :func:`approval.decision_model.decide` said) but a pass is
never taken for them — the human gate asks again. ``/gate ok <id>`` says the pass was right and
clears the hold.

The store is an in-memory dict for the running process, made durable as one JSON line per event in
``<home>/logs/decision_gate_feedback.jsonl``: a restart, a later ``gate status`` and a second process
(the gate can run in a worker while the chat answers in the gateway) all see the same holds. The
first look folds the file in, and a file changed since (mtime/size) is folded again, so a hold marked
elsewhere is honoured here.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger("approval.gate")

LOG_NAME = "decision_gate_feedback.jsonl"
LOG_TAIL_LINES = 50_000
EVENT_COMMAND_LIMIT = 500

_lock = threading.Lock()
# (session id, pattern key) -> the verdict id whose pass a person marked wrong.
_denied: dict[tuple[str, str], str] = {}
# verdict id -> (session id, the pattern keys that record carried), so a bare ``mark_ok(id)`` can
# clear what a ``mark_wrong`` of that id set.
_verdicts: dict[str, tuple[str, tuple[str, ...]]] = {}
# (path, mtime_ns, size) of the log as last folded in; None until the first look.
_folded: tuple[str, int, int] | None = None


def _utc_now() -> str:
    """Current UTC time as ISO 8601 with a ``Z`` suffix."""
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _hermes_home() -> Path:
    """Hermes home of this profile, read at call time."""
    from hermes_constants import get_hermes_home
    return get_hermes_home()


def feedback_log_path(home: Path | None = None) -> Path:
    """``<home>/logs/decision_gate_feedback.jsonl``."""
    base = Path(home) if home is not None else _hermes_home()
    return base / "logs" / LOG_NAME


def _keys(pattern_keys) -> tuple[str, ...]:
    """The pattern keys of an event, deduplicated and in order; empty strings dropped."""
    seen: dict[str, None] = {}
    for key in pattern_keys or ():
        text = str(key or "").strip()
        if text:
            seen.setdefault(text, None)
    return tuple(seen)


def _apply(event: dict) -> None:
    """Fold one event into memory. Caller holds ``_lock``."""
    session_id = str(event.get("session_id") or "")
    verdict_id = str(event.get("verdict_id") or "")
    keys = _keys(event.get("pattern_keys"))
    if event.get("verdict") == "wrong":
        for key in keys:
            _denied[(session_id, key)] = verdict_id
        if verdict_id and keys:
            _verdicts[verdict_id] = (session_id, keys)
        return
    if event.get("verdict") == "ok":
        cleared = keys or (_verdicts.get(verdict_id) or (session_id, ()))[1]
        for key in cleared:
            if _denied.get((session_id, key)) == verdict_id:
                _denied.pop((session_id, key), None)
        _verdicts.pop(verdict_id, None)


def _refresh() -> None:
    """Fold the log in when it changed since the last look. Never raises into the gate."""
    global _folded
    path = feedback_log_path()
    try:
        stat = path.stat()
        signature = (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        signature = (str(path), 0, 0)
    with _lock:
        if signature == _folded:
            return
        _folded = signature
        if signature[2] == 0:
            return
        # Replay the tail from scratch: holds never expire, and a full replay cannot leave a stale
        # hold behind that an "ok" line in the file already cleared.
        _denied.clear()
        _verdicts.clear()
        for event in _read_events(path, LOG_TAIL_LINES):
            _apply(event)


def _read_events(path: Path, max_lines: int) -> list[dict]:
    """Decoded events from the end of *path*, oldest first; a malformed line is skipped."""
    lines: list[str] = []
    try:
        with path.open("rb") as handle:
            handle.seek(0, 2)
            position = handle.tell()
            block, data = 1 << 16, b""
            while position > 0 and data.count(b"\n") <= max_lines:
                step = min(block, position)
                position -= step
                handle.seek(position)
                data = handle.read(step) + data
    except OSError:
        return []
    lines = data.decode("utf-8", "replace").splitlines()
    if position > 0:
        lines = lines[1:]
    events: list[dict] = []
    for line in lines[-max_lines:] if max_lines > 0 else []:
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _append_event(event: dict, home: Path | None = None) -> None:
    """One JSON line per event; a failed write is logged, never raised into the gate."""
    global _folded
    try:
        path = feedback_log_path(home)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        stat = path.stat()
        with _lock:
            _folded = (str(path), stat.st_mtime_ns, stat.st_size)
    except Exception as exc:
        logger.warning("decision gate: feedback log not written (%s: %s)", type(exc).__name__, exc, exc_info=True)


def mark_wrong(session_key: str, pattern_keys, *, verdict_id: str = "",
               command: str = "", home: Path | None = None) -> dict:
    """Hold every class in *pattern_keys* for *session_key*: no model pass on them from now on.

    The event is the record of the judgement: it names the verdict it answers so ``mark_ok`` of the
    same id can lift the hold. An empty key list still logs the judgement (a pass someone judged
    wrong), it just holds nothing.
    """
    event = {
        "ts": _utc_now(),
        "session_id": str(session_key or ""),
        "verdict_id": str(verdict_id or ""),
        "verdict": "wrong",
        "pattern_keys": list(_keys(pattern_keys)),
        "command": str(command or "")[:EVENT_COMMAND_LIMIT],
    }
    with _lock:
        _apply(event)
    _append_event(event, home)
    return event


def mark_ok(verdict_id: str, *, session_key: str = "", pattern_keys=(),
            command: str = "", home: Path | None = None) -> dict:
    """Clear what a wrong verdict held; *pattern_keys* names them, else the id's own record does.

    ``session_key`` empty means "the session that verdict was marked wrong in". An id nothing holds
    still logs the judgement, so ``gate status`` counts what people answered.
    """
    with _lock:
        known_session, known_keys = _verdicts.get(str(verdict_id or ""), ("", ()))
    cleared = _keys(pattern_keys) or known_keys
    event = {
        "ts": _utc_now(),
        "session_id": str(session_key or known_session or ""),
        "verdict_id": str(verdict_id or ""),
        "verdict": "ok",
        "pattern_keys": list(cleared),
        "command": str(command or "")[:EVENT_COMMAND_LIMIT],
    }
    with _lock:
        _apply(event)
    _append_event(event, home)
    return event


def is_denied_by_feedback(session_key: str, pattern_key: str) -> bool:
    """True when a person marked this class wrong in this session and has not cleared it."""
    key = str(pattern_key or "")
    if not key:
        return False
    try:
        _refresh()
    except Exception as exc:  # a broken log must not decide a gate
        logger.debug("decision gate: feedback lookup failed (%s: %s)", type(exc).__name__, exc, exc_info=True)
        return False
    with _lock:
        return (str(session_key or ""), key) in _denied


def denied_keys(session_key: str) -> frozenset[str]:
    """The classes held in *session_key*, for a status line or a test."""
    try:
        _refresh()
    except Exception as exc:
        logger.debug("decision gate: feedback keys unreadable (%s: %s)", type(exc).__name__, exc, exc_info=True)
        return frozenset()
    with _lock:
        return frozenset(key for (session, key) in _denied if session == str(session_key or ""))


def read_events(home: Path | None = None, *, tail_lines: int = LOG_TAIL_LINES) -> list[dict]:
    """The feedback events in the log's tail, oldest first."""
    return _read_events(feedback_log_path(home), tail_lines)


def count_events(home: Path | None = None) -> int:
    """How many feedback events the log's tail holds."""
    return len(read_events(home))


def clear(session_key: str | None = None) -> None:
    """Forget holds in memory (one session, or every session). The log is left untouched."""
    with _lock:
        if session_key is None:
            _denied.clear()
            _verdicts.clear()
        else:
            wanted = str(session_key)
            for pair in [pair for pair in _denied if pair[0] == wanted]:
                _denied.pop(pair, None)
            for verdict_id, (session, _keys_) in [entry for entry in _verdicts.items()]:
                if session == wanted:
                    _verdicts.pop(verdict_id, None)


def _forget_file_state() -> None:
    """Drop the folded-file signature so the next look re-reads the log (tests, new home)."""
    global _folded
    with _lock:
        _folded = None
