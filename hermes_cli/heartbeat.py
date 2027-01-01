"""Session heartbeats — recurring re-entry prompts for the current session.

Session-scoped and in-process (CLI or gateway must be running); durable cross-process scheduling stays
``hermes cron``. Invariants (mirrors hermes_cli/goals/): injection is a plain user message — no system-prompt
mutation or toolset swap, so prompt caching stays intact — and a real user message always wins:
heartbeats only fire into an idle session with an empty input queue."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

MIN_INTERVAL_SECONDS = 60  # floor: re-entering more often than once a minute is a busy-loop, not a heartbeat
POLL_SECONDS = 5.0  # how often drivers poll for due heartbeats; not user-facing

# File mode (``/loop file <interval> [path]``): the stored prompt carries this marker instead of literal
# orders, and the wakeup reads the orders file FRESH on every tick, so the file — not the stored prompt —
# is the live standing-orders document.
HEARTBEAT_FILE_MARKER = "file:"
DEFAULT_HEARTBEAT_FILE = "HEARTBEAT.md"  # relative to hermes home when the marker carries no path
HEARTBEAT_FILE_MAX_BYTES = 32768  # render-time read cap: these are orders, not a manuscript

HEARTBEAT_PROMPT_TEMPLATE = (
    "[Heartbeat — recurring instruction, fires every {interval}]\n{prompt}\n\n"
    "If there is nothing meaningful to do or report for this instruction "
    "right now, reply briefly that nothing has changed and stop — do not invent work."
)

_INTERVAL_RE = re.compile(
    r"^\s*(?:every\s+)?(\d+(?:\.\d+)?)\s*(s|sec|secs|seconds?|m|min|mins|minutes?|h|hr|hrs|hours?|d|days?)\s*$", re.IGNORECASE)

_UNIT_SECONDS = {
    **dict.fromkeys(("s", "sec", "secs", "second", "seconds"), 1),
    **dict.fromkeys(("m", "min", "mins", "minute", "minutes"), 60),
    **dict.fromkeys(("h", "hr", "hrs", "hour", "hours"), 3600),
    **dict.fromkeys(("d", "day", "days"), 86400),
}

# field -> (coercer, default used when the stored value is missing/falsy)
_STATE_FIELDS = {
    "prompt": (str, ""), "interval_seconds": (int, 0), "status": (str, "active"),
    "created_at": (float, 0.0), "last_fired_at": (float, 0.0), "fire_count": (int, 0),
}


def parse_interval(text: str) -> Optional[int]:
    """Parse ``10m`` / ``every 2h`` / ``every 90 minutes`` into seconds.

    None when not an interval; below ``MIN_INTERVAL_SECONDS`` returns -1 so callers can tell "too small" apart.
    """
    seconds = interval_seconds(text)
    if seconds is None:
        return None
    return -1 if seconds < MIN_INTERVAL_SECONDS else seconds


def interval_seconds(text: str) -> Optional[int]:
    """``10m`` / ``1.5h`` / ``every 90 minutes`` → seconds with no floor (``/loop`` takes the same spellings)."""
    m = _INTERVAL_RE.match(text) if text else None
    return int(float(m.group(1)) * _UNIT_SECONDS[m.group(2).lower()]) if m else None


def format_interval(seconds: int) -> str:
    """Human-readable interval (``600`` → ``10m``)."""
    seconds = int(seconds)
    units = ((86400, "d"), (3600, "h"), (60, "m"))
    return next((f"{seconds // unit}{suffix}" for unit, suffix in units if seconds % unit == 0), f"{seconds}s")


def heartbeat_file_path(stored_prompt: str) -> Optional[Path]:
    """Resolve a file-mode stored prompt to its orders path; ``None`` when the prompt is not file-mode.

    An empty path after the marker means the default (``DEFAULT_HEARTBEAT_FILE`` in hermes home).
    Relative paths anchor to hermes home, so a loop restored after a restart resolves identically.
    """
    if not stored_prompt.startswith(HEARTBEAT_FILE_MARKER):
        return None
    raw = stored_prompt[len(HEARTBEAT_FILE_MARKER):].strip()
    if not raw:
        raw = DEFAULT_HEARTBEAT_FILE
    path = Path(os.path.expanduser(raw))
    if not path.is_absolute():
        from hermes_constants import get_hermes_home

        path = get_hermes_home() / path
    return path


def read_heartbeat_file(path: Path) -> str:
    """Read the orders file for render/validation; raise a descriptive ``ValueError`` on any failure."""
    try:
        stat = path.stat()
    except OSError as exc:
        raise ValueError(f"orders file unreadable: {path} ({exc.strerror or exc})") from exc
    if not path.is_file():
        raise ValueError(f"orders path is not a regular file: {path}") from None
    if stat.st_size > HEARTBEAT_FILE_MAX_BYTES:
        raise ValueError(
            f"orders file too large ({stat.st_size}B > {HEARTBEAT_FILE_MAX_BYTES}B cap): {path}"
        ) from None
    try:
        return loop_file_body(path, path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"orders file read failed: {path} ({exc})") from exc


_LOOP_FILE_KEYS = ("interval", "times", "until", "forever", "later", "grace", "delay", "live",
                   "orders", "prompt")


def loop_file_body(path: Path, text: str) -> str:
    """The body of a ``$HERMES_HOME/loops/<name>.md`` loop file — a ``key: value`` header above a
    ``---`` line is spec, not orders, so file mode only ever reads what follows it.

    The header counts only when every non-blank line above the separator is ``key: value`` with a known
    loop-file key; a plain orders file that happens to contain a Markdown rule is returned whole."""
    try:
        if path.parent.name != "loops":
            return text
    except Exception:
        return text
    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.strip() == "---":
            head = [ln.strip() for ln in lines[:i] if ln.strip()]
            if head and all(
                (m := re.match(r"^([A-Za-z_]+)\s*:", ln)) and m.group(1).lower() in _LOOP_FILE_KEYS
                for ln in head
            ):
                return "".join(lines[i + 1:]).lstrip("\n")
            return text
    return text


def load_orders(stored_prompt: str) -> tuple[bool, str]:
    """``(dormant, orders)`` for a stored prompt: file mode reads its orders file ONCE, now.

    ``dormant`` True means the orders file exists and says nothing — the driver must NOT claim a tick
    (nothing injected, nothing recorded; the user writes orders and the next poll obeys them). A missing
    or unreadable file is never dormant: ``orders`` carries the loud failure instead, so a deleted file
    can never pass as blank. Non-file prompts pass through unchanged.
    """
    if not stored_prompt.startswith(HEARTBEAT_FILE_MARKER):
        return False, stored_prompt
    path = heartbeat_file_path(stored_prompt)
    if path is None:  # defensive: marker present but resolver disagreed — default orders file
        path = Path(DEFAULT_HEARTBEAT_FILE)
    try:
        orders = read_heartbeat_file(path)
    except ValueError as exc:
        # Fail loud: the tick template's quiet mode means "nothing changed", so an unreadable orders file
        # must NEVER render as "nothing happened". Name the failure, report it, keep the guardrail pointed
        # at recovery.
        return False, (
            "ORDERS FILE FAILED TO READ — report this failure briefly and stop.\n"
            f"file: {path}\nerror: {exc}\n"
            "Fix or delete the file, or re-issue the loop. Do not invent work."
        )
    if not orders.strip():
        return True, ""
    return False, orders


def orders_file_is_blank(stored_prompt: str) -> bool:
    """True when a file-mode prompt's orders file exists but says nothing — deliberate dormancy."""
    return load_orders(stored_prompt)[0]


def resolve_orders(stored_prompt: str) -> str:
    """The orders text to inject for *stored_prompt*; file mode reads the file FRESH on every call."""
    dormant, orders = load_orders(stored_prompt)
    if not dormant:
        return orders
    path = heartbeat_file_path(stored_prompt) or Path(DEFAULT_HEARTBEAT_FILE)
    return (
        "ORDERS FILE IS EMPTY — report that briefly and stop. Do not invent work.\n"
        f"file: {path}"
    )


def heartbeat_orders_display(stored_prompt: str) -> str:
    """How a stored prompt reads in user-facing output (basename only).

    File mode reports the orders file, never the raw ``file:`` marker — a recurring instruction that reads
    its text from a file otherwise displays as a bare marker, which reads like a malformed prompt. The
    BASENAME is the whole display: outbound replies that contain an existing local path have the file
    attached by the message pipeline, so a status line carrying the absolute path would ship the orders
    document to whoever is reading. Never lie about resolution: ``(unresolved)`` when it cannot resolve.
    """
    if not stored_prompt.startswith(HEARTBEAT_FILE_MARKER):
        return stored_prompt
    path = heartbeat_file_path(stored_prompt)
    return f"File loaded: {path.name}" if path else "File loaded: (unresolved)"


def validate_orders_file(stored_prompt: str) -> None:
    """Set-time strictness for a file-mode prompt: the orders file must EXIST and be readable NOW.

    No auto-create, in either form: the orders file is a document the user maintains, so a missing file at
    set time is a real problem to surface NOW, not an empty file to write into on their behalf. A
    blank-but-existing file stays honored (dormant — see :func:`load_orders`). Fail fast, so a typo'd path
    surfaces at set time, not silently on tick forty-seven.
    """
    if not stored_prompt.startswith(HEARTBEAT_FILE_MARKER):
        return
    path = heartbeat_file_path(stored_prompt) or Path(DEFAULT_HEARTBEAT_FILE)
    if not path.exists():
        raise ValueError(
            f"orders file does not exist: {path} — create it first "
            f"(a blank file is honored as quietly idle), or give /loop file an explicit path."
        )
    try:
        read_heartbeat_file(path)
    except ValueError as exc:
        raise ValueError(f"file-mode loop check failed: {exc}") from exc


@dataclass
class HeartbeatState:
    """Serializable per-session heartbeat."""

    prompt: str
    interval_seconds: int
    status: str = "active"          # active | paused | cleared
    created_at: float = 0.0
    last_fired_at: float = 0.0
    fire_count: int = 0

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> HeartbeatState:
        data = json.loads(raw)
        return cls(**{name: coerce(data.get(name) or default) for name, (coerce, default) in _STATE_FIELDS.items()})

    def is_due(self, now: Optional[float] = None) -> bool:
        if self.status != "active" or not self.prompt or self.interval_seconds <= 0:
            return False
        return (time.time() if now is None else now) - (self.last_fired_at or self.created_at) >= self.interval_seconds

    def render_prompt(self) -> str:
        # File mode: the orders are read FRESH here, on every tick — the file is the live document.
        orders = resolve_orders(self.prompt)
        return HEARTBEAT_PROMPT_TEMPLATE.format(interval=format_interval(self.interval_seconds), prompt=orders)


def _get_session_db() -> Optional[Any]:
    """Persistence goes through the goals module's per-HERMES_HOME cached store handle (one shared handle)."""
    try:
        from hermes_cli.goals.manager import _get_session_db as _goals_db
        return _goals_db()
    except Exception as exc:  # pragma: no cover
        logger.debug("HeartbeatManager: store bootstrap failed (%s)", exc)
        return None


_META_PREFIX = "heartbeat:"
_CLAIM_LOCK = threading.Lock()  # every driver of a session's heartbeat runs in its owning gateway process


def load_heartbeat(session_id: str) -> Optional[HeartbeatState]:
    db = _get_session_db() if session_id else None
    if db is None:
        return None
    try:
        raw = db.state_meta.get(_META_PREFIX + session_id)
    except Exception as exc:
        logger.debug("HeartbeatManager: get_meta failed: %s", exc)
        return None
    try:
        state = HeartbeatState.from_json(raw) if raw else None
    except Exception as exc:
        logger.warning("HeartbeatManager: could not parse stored heartbeat for %s: %s", session_id, exc)
        return None
    return None if state is None or state.status == "cleared" else state


def store_active_heartbeat_ids(db: Any) -> Optional[set[str]]:
    """Session IDs of ACTIVE ``heartbeat:*`` rows in *db*; None when a row cannot be parsed (unknown, so
    the caller keeps its full sweep). ``clear``/``pause`` keep their rows (status ``cleared``/``paused``),
    so key existence alone is not "active". Read errors propagate: "unavailable" is the caller's call."""
    active: set[str] = set()
    for entry in db.state_meta.list_prefix(_META_PREFIX):
        try:
            if HeartbeatState.from_json(entry.value).status == "active":
                active.add(entry.key[len(_META_PREFIX):])
        except (AttributeError, TypeError, ValueError, OverflowError):
            return None
    return active


def store_has_active_heartbeat(db: Any) -> bool:
    active = store_active_heartbeat_ids(db)
    return active is None or bool(active)


def save_heartbeat(session_id: str, state: HeartbeatState) -> None:
    if not session_id:
        return
    db = _get_session_db()
    if db is None:
        from hermes_cli.goals.manager import _warn_dropped_write
        _warn_dropped_write("HeartbeatManager", "heartbeat", session_id)
        return
    try:
        db.state_meta.set(_META_PREFIX + session_id, state.to_json())
    except Exception as exc:
        logger.debug("HeartbeatManager: set_meta failed: %s", exc)


class HeartbeatManager:
    """Per-session heartbeat state + due-tick decisions; the surface CLI + gateway talk to.

    Drivers (CLI thread / gateway task) call :meth:`due_prompt` on a poll cadence while the session is
    idle; a non-None return is the user-role message to inject.
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self._state: Optional[HeartbeatState] = load_heartbeat(session_id)
        self._last_claim: Optional[tuple[float, int]] = None  # (last_fired_at, fire_count) before the last due_prompt

    @property
    def state(self) -> Optional[HeartbeatState]:
        return self._state

    def has_heartbeat(self) -> bool:
        return self._state is not None and self._state.status in {"active", "paused"}

    def is_active(self) -> bool:
        return self._state is not None and self._state.status == "active"

    def status_line(self) -> str:
        s = self._state
        if s is None:
            return ("No heartbeat. Set one with /loop <interval> <prompt> --later --forever "
                    "or /loop file <interval> [path].")
        every = format_interval(s.interval_seconds)
        fired = f", fired {s.fire_count}×" if s.fire_count else ""
        body = heartbeat_orders_display(s.prompt)
        if s.prompt.startswith(HEARTBEAT_FILE_MARKER):
            # BASENAME only (see heartbeat_orders_display). A blank file is idle, not broken: say so.
            path = heartbeat_file_path(s.prompt)
            try:
                if path is not None:
                    if not path.read_text(encoding="utf-8").strip():
                        body += " (blank — idle)"
                    else:
                        mtime = time.strftime("%H:%M", time.localtime(path.stat().st_mtime))
                        body += f" (modified {mtime})"
            except (OSError, UnicodeDecodeError):
                pass
        if s.status == "active":
            next_in = max(0, int((s.last_fired_at or s.created_at) + s.interval_seconds - time.time()))
            return f"♥ Heartbeat (every {every}, next in ~{next_in}s{fired}): {body}"
        icon = "⏸ " if s.status == "paused" else ""
        return f"{icon}Heartbeat ({s.status}, every {every}{fired}): {body}"

    def set(self, prompt: str, interval_seconds: int) -> HeartbeatState:
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("heartbeat prompt is empty")
        interval_seconds = int(interval_seconds)
        if interval_seconds < MIN_INTERVAL_SECONDS:
            raise ValueError(f"interval must be at least {MIN_INTERVAL_SECONDS}s")
        validate_orders_file(prompt)
        self._state = HeartbeatState(prompt=prompt, interval_seconds=interval_seconds, status="active",
                                     created_at=time.time())
        save_heartbeat(self.session_id, self._state)
        return self._state

    def _set_status(self, status: str, *, reanchor: bool = False) -> Optional[HeartbeatState]:
        if not self._state:
            return None
        with _CLAIM_LOCK:  # a stop landing inside a claim's reread-then-write would be overwritten by it
            self._state.status = status
            if reanchor:
                self._state.last_fired_at = time.time()
            save_heartbeat(self.session_id, self._state)
        return self._state

    def pause(self) -> Optional[HeartbeatState]:
        return self._set_status("paused")

    def resume(self) -> Optional[HeartbeatState]:
        # Re-anchor so resuming doesn't instantly fire a stale tick.
        return self._set_status("active", reanchor=True)

    def clear(self) -> bool:
        cleared = self._set_status("cleared") is not None
        self._state = None
        return cleared

    def due_prompt(self, now: Optional[float] = None) -> Optional[str]:
        """Return the injection prompt if the heartbeat is due, else None.

        The fire is recorded immediately (before the turn runs) so overlapping polls or a long turn can never
        double-fire the same tick. Missed ticks coalesce: the anchor resets to NOW, not the theoretical
        schedule.
        """
        with _CLAIM_LOCK:
            s = self._state
            if s is None or not s.is_due(now):
                return None
            if orders_file_is_blank(s.prompt):
                # Blank orders = deliberate dormancy: the file exists, says nothing, so the tick is NEVER
                # claimed — nothing injected, nothing recorded, silence is correct. The user writes orders,
                # the next poll obeys them. Only an unreadable file falls through to render, which surfaces
                # the loud failure (a deleted file must not pass as blank).
                return None
            # Compare-and-set on the stored row: the gateway poller and a viewer's due_prompt RPC each hold
            # their own manager over it, and only one may take the tick. A row cleared or paused since is lost too.
            stored = load_heartbeat(self.session_id)
            if stored is None or stored.status != "active" or (
                    stored.last_fired_at, stored.fire_count) != (s.last_fired_at, s.fire_count):
                self._state = stored
                return None
            self._last_claim = (s.last_fired_at, s.fire_count)
            s.last_fired_at = now if now is not None else time.time()
            s.fire_count += 1
            save_heartbeat(self.session_id, s)
            return s.render_prompt()

    def abandon_fire(self) -> bool:
        """Rewind the fire recorded by the last :meth:`due_prompt` whose turn never started, so the tick stays
        due for the next poll instead of being silently consumed. Mirrors ``LoopManager.abandon_tick``. Skipped
        (False) when the persisted state moved on — a pause/resume/clear that landed in between wins."""
        claim, s = self._last_claim, self._state
        if claim is None or s is None:
            return False
        current = load_heartbeat(self.session_id)
        if current is None or current.status != "active" or (current.last_fired_at, current.fire_count) != (
                s.last_fired_at, s.fire_count):
            return False
        s.last_fired_at, s.fire_count = claim
        self._last_claim = None
        save_heartbeat(self.session_id, s)
        return True


def migrate_heartbeat_to_session(old_session_id: str, new_session_id: str) -> bool:
    """Carry a heartbeat across a compression session rotation (copy to child, archive parent, never raise).

    Same shape as ``goals.migrate_goal_to_session``.
    """
    if not old_session_id or not new_session_id or old_session_id == new_session_id:
        return False
    try:
        state = load_heartbeat(old_session_id)
        if state is None or load_heartbeat(new_session_id) is not None:
            return False
        save_heartbeat(new_session_id, state)
        state.status = "cleared"
        save_heartbeat(old_session_id, state)
        return True
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("HeartbeatManager: migration failed: %s", exc)
        return False


__all__ = [
    "DEFAULT_HEARTBEAT_FILE",
    "HEARTBEAT_FILE_MARKER",
    "HEARTBEAT_FILE_MAX_BYTES",
    "HEARTBEAT_PROMPT_TEMPLATE",
    "MIN_INTERVAL_SECONDS",
    "POLL_SECONDS",
    "HeartbeatManager",
    "HeartbeatState",
    "format_interval",
    "heartbeat_file_path",
    "heartbeat_orders_display",
    "load_heartbeat",
    "load_orders",
    "migrate_heartbeat_to_session",
    "orders_file_is_blank",
    "parse_interval",
    "read_heartbeat_file",
    "resolve_orders",
    "save_heartbeat",
    "validate_orders_file",
]
