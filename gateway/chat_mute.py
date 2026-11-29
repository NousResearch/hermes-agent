"""Per-chat mute store for the gateway (the ``/mute`` toggle).

"Be quiet" is a *state command handled by the harness*, not conversational
input the model gets to argue with. While a chat is muted the gateway drops a
person's ordinary messages there deterministically — no agent turn, no tokens,
no reply. Slash commands always pierce the mute so a second ``/mute`` (and
everything else) keeps working.

A message is judged by when it ARRIVED (``MessageEvent._received_at``), not by
when it reaches the gate: a text batch flushed after the second ``/mute`` still
drops a message sent while muted, and one sent just before ``/mute`` still runs.
A turn the gateway already accepted (queued, or produced by a slash command) is
never re-judged. The runner owns those exemptions (``_mute_drops``).

State lives in ``{process HERMES_HOME}/.chat_mutes.json`` so a mute survives
gateway restarts. Keys are the runner's ``(bot, chat)`` key (the voice-mode key:
``[<bot profile>:]<platform>:<chat_id>``), so two bots in one chat mute
independently. Each entry is the chat's recent mute intervals,
``{"intervals": [[<muted at>, <ends at|null>], ...]}``: null is indefinite, an
unmute closes the live one at the unmute's arrival, and ``/mute <duration>``
while muted moves its end, never its start. Closed intervals are kept briefly
for messages still in a text batch, then pruned on the next write. A text batch
never spans a toggle either: ``/mute`` dispatches the chat's pending batch first.

Reads never raise: an unreadable or corrupt store reads as "nothing muted"
(fail-open — a broken marker file must never silence every chat).
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any, Optional

from hermes_constants import get_process_hermes_home
from utils import atomic_json_write
from utils.files import read_json_or_empty

logger = logging.getLogger(__name__)

_MUTE_STORE_FILENAME = ".chat_mutes.json"
# How long a closed interval still judges late-flushed messages (text batches wait seconds).
_CLOSED_RETENTION_S = 600.0

# /mute duration argument: bare integer = minutes; suffixed forms m/h/d.
_DURATION_RE = re.compile(r"^(\d+)\s*(m|min|mins|minutes?|h|hr|hrs|hours?|d|days?)?$", re.IGNORECASE)

_UNIT_SECONDS = {
    "m": 60,
    "h": 3600,
    "d": 86400,
}


def _store_path() -> Path:
    return get_process_hermes_home() / _MUTE_STORE_FILENAME


def _load_store() -> dict[str, dict[str, Any]]:
    return {k: v for k, v in read_json_or_empty(_store_path()).items() if isinstance(v, dict)}


def _end(value: Any) -> float:
    try:
        return float("inf") if value is None else float(value)
    except (TypeError, ValueError):
        # An unparsable end degrades to indefinite: the user asked for silence, and only a
        # second /mute (or a valid expiry) ends it.
        return float("inf")


def _intervals(entry: Any) -> list[list[Any]]:
    """The entry's ``[start, end|None]`` intervals; anything malformed is skipped (fail open)."""
    rows = entry.get("intervals") if isinstance(entry, dict) else None
    out = []
    for row in rows if isinstance(rows, list) else ():
        if isinstance(row, list) and len(row) == 2 and isinstance(row[0], (int, float)):
            out.append([float(row[0]), row[1]])
    return out


def _live(intervals: list[list[Any]], at: float) -> Optional[list[Any]]:
    return next((row for row in intervals if row[0] <= at < _end(row[1])), None)


def is_muted(key: str, at: Optional[float] = None) -> bool:
    """True when the chat under *key* was muted at *at* (default: now)."""
    return _live(_intervals(_load_store().get(key)), time.time() if at is None else at) is not None


def any_mutes() -> bool:
    """True when some chat has a mute on record: no store means no per-message key lookup."""
    return bool(_load_store())


def event_muted(event: Any, key: str) -> bool:
    """True when *event* is a person's ordinary message that arrived while *key* was muted."""
    if event.internal or event._mute_exempt or event.get_command():
        return False
    if not is_muted(key, at=event._received_at):
        return False
    logger.debug("Dropping message for muted chat %s", key)
    return True


def _write(key: str, intervals: list[list[Any]], now: float) -> None:
    store = {}
    for name, entry in {**_load_store(), key: {"intervals": intervals}}.items():
        kept = [row for row in _intervals(entry) if _end(row[1]) > now - _CLOSED_RETENTION_S]
        if kept:
            store[name] = {"intervals": kept}
    atomic_json_write(_store_path(), store)


def set_chat_mute(key: str, duration_seconds: Optional[float] = None,
                  at: Optional[float] = None) -> dict[str, Any]:
    """Mute *key* from *at* (the /mute's arrival; default now), indefinitely or for
    ``duration_seconds``. A mute already live at *at* keeps its start and takes the new end, so a
    message that arrived during it stays muted. Returns ``{"muted_at", "expires_at"}`` of the live mute."""
    start = time.time() if at is None else at
    end = (start + duration_seconds) if duration_seconds is not None else None
    intervals = _intervals(_load_store().get(key))
    live = _live(intervals, start)
    if live is None:
        intervals.append([start, end])
    else:
        live[1] = end
    _write(key, intervals, start)
    return {"muted_at": (live or [start])[0], "expires_at": end}


def clear_chat_mute(key: str, at: Optional[float] = None) -> bool:
    """Close *key*'s live mute at *at* (default now). Returns False when it was not muted."""
    end = time.time() if at is None else at
    intervals = _intervals(_load_store().get(key))
    live = _live(intervals, end)
    if live is None:
        return False
    live[1] = end
    _write(key, intervals, end)
    return True


def parse_mute_duration(arg: str) -> tuple[bool, Optional[float]]:
    """Parse a ``/mute`` duration argument.

    Returns ``(ok, seconds)``. ``seconds`` is None for an indefinite mute
    (empty arg or "on"). ``ok`` False means the argument was unrecognized.
    """
    arg = (arg or "").strip().lower()
    if arg in {"", "on"}:
        return True, None
    m = _DURATION_RE.match(arg)
    if not m:
        return False, None
    value = int(m.group(1))
    if value <= 0:
        return False, None
    unit = (m.group(2) or "m")[0].lower()
    return True, float(value * _UNIT_SECONDS[unit])


def format_remaining(entry: dict[str, Any], now: Optional[float] = None) -> str:
    """Human-readable remaining time for a mute entry ('' when indefinite)."""
    expires_at = entry.get("expires_at")
    if expires_at is None:
        return ""
    now = time.time() if now is None else now
    try:
        # Ceil so a freshly set "2h" mute reads "2h 0m", not "1h 59m".
        remaining = max(0, -int(-(float(expires_at) - now) // 1))
    except (TypeError, ValueError):
        return ""
    if remaining >= 86400:
        return f"{remaining // 86400}d {(remaining % 86400) // 3600}h"
    if remaining >= 3600:
        return f"{remaining // 3600}h {(remaining % 3600) // 60}m"
    return f"{max(1, remaining // 60)}m"
