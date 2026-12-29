"""One-shot self-wake: the agent's own alarm for the chat it is working in (#122444).

The agent arms it with the ``schedule_wake`` tool. The gateway owns every session, whatever surface it
is open on, so one driver fires them all: ``GatewayGoalsMixin._wake_fire_one``, on the ``/loop``
watcher's tick. One row per session (``wake:<session_id>`` in ``state_meta``) that follows compression
rotations; it stays after firing so the ``wake.max_fires`` budget survives re-arms.

The turn text is always the rendered template, so a prompt the model wrote as ``/exit`` or ``!cmd``
is chat text, never a command.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

_META_PREFIX = "wake:"
DEFAULT_MAX_FIRES = 100
_ROW_LOCK = threading.Lock()  # the tool arms and the watcher settles in the same gateway process

WAKE_PROMPT_TEMPLATE = (
    "[Wake: the one-shot instruction you scheduled for yourself]\n{prompt}\n\n"
    "If nothing needs doing, say so briefly and stop. Schedule another wake only while work is outstanding."
)


@dataclass
class WakeState:
    """``status``: active (armed), done (fired, or dropped with its closed chat), cleared (moved to a
    compression child). ``created_at`` names this arming: the admission identity and the settle check."""

    prompt: str
    fires_at: float
    session_key: str = ""
    status: str = "active"
    fire_count: int = 0
    created_at: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> WakeState:
        d = json.loads(raw)
        return cls(prompt=str(d["prompt"]), fires_at=float(d["fires_at"]), session_key=str(d.get("session_key") or ""),
                   status=str(d.get("status") or "active"), fire_count=int(d.get("fire_count") or 0),
                   created_at=float(d.get("created_at") or 0.0))

    def render_prompt(self) -> str:
        return WAKE_PROMPT_TEMPLATE.format(prompt=self.prompt)


def max_fires() -> int:
    """``wake.max_fires`` (0 = unlimited); the default on a value that is not a number."""
    from hermes_cli.config import load_config
    value = ((load_config() or {}).get("wake") or {}).get("max_fires", DEFAULT_MAX_FIRES)
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return DEFAULT_MAX_FIRES


def _meta() -> Any:
    """The state rows of the bound profile's store, through the goals module's cached handle."""
    from hermes_cli.goals.manager import _get_session_db
    db = _get_session_db()
    if db is None:
        raise RuntimeError("the session store is unavailable")
    return db.state_meta


def _parse(raw: Any, key: str) -> Optional[WakeState]:
    try:
        return WakeState.from_json(raw) if raw else None
    except (ValueError, TypeError, KeyError) as exc:
        logger.warning("Ignoring an unreadable wake row %s: %s", key, exc)
        return None


def load_wake(session_id: str) -> Optional[WakeState]:
    state = _parse(_meta().get(_META_PREFIX + session_id), session_id)
    return None if state is None or state.status == "cleared" else state


def store_active_wakes(db: Any) -> list[tuple[str, WakeState]]:
    """``[(session_id, WakeState), ...]`` for every armed wake in *db*. Read errors propagate."""
    rows = ((e.key[len(_META_PREFIX):], _parse(e.value, e.key)) for e in db.state_meta.list_prefix(_META_PREFIX))
    return [(sid, state) for sid, state in rows if state is not None and state.status == "active"]


def schedule_wake(session_id: str, prompt: str, fires_at: float, *, session_key: str = "") -> WakeState:
    """Arm *session_id*'s wake, replacing one already armed. Raises ``ValueError`` once the session has
    used its fire budget and ``RuntimeError`` when the store is unavailable: never a wake nobody saved."""
    limit = max_fires()
    with _ROW_LOCK:
        previous = load_wake(session_id)
        fired = previous.fire_count if previous is not None else 0
        if limit and fired >= limit:
            raise ValueError(f"this chat has used its {limit} self-scheduled wakes (wake.max_fires); "
                             "tell the user instead of scheduling another")
        state = WakeState(prompt=prompt, fires_at=fires_at, session_key=session_key, fire_count=fired,
                          created_at=time.time())
        _meta().set(_META_PREFIX + session_id, state.to_json())
    return state


def settle_wake(session_id: str, state: WakeState, *, fired: bool) -> None:
    """Mark *state* done: its turn is queued (*fired*) or its chat is closed. A wake armed since is kept."""
    with _ROW_LOCK:
        current = load_wake(session_id)
        if current is None or current.status != "active" or current.created_at != state.created_at:
            return
        current.status = "done"
        current.fire_count += int(fired)
        _meta().set(_META_PREFIX + session_id, current.to_json())


def cancel_wake(session_id: str) -> None:
    """The user closed this chat or left it with /new. Best effort: the watcher drops a closed chat's wake too."""
    try:
        state = load_wake(session_id)
        if state is not None:
            settle_wake(session_id, state, fired=False)
    except Exception:
        logger.warning("Could not cancel the self-wake of %s", session_id, exc_info=True)


def migrate_wake_to_session(old_session_id: str, new_session_id: str) -> None:
    """Carry the wake and its fire count to a compression child."""
    with _ROW_LOCK:
        state = load_wake(old_session_id)
        if state is None or old_session_id == new_session_id or load_wake(new_session_id) is not None:
            return
        _meta().set(_META_PREFIX + new_session_id, state.to_json())
        state.status = "cleared"
        _meta().set(_META_PREFIX + old_session_id, state.to_json())
