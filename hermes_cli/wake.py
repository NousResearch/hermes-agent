"""One-shot session wake deadlines - the orchestrator's own alarm (#122444).

Inspired by ChatGPT Work's dots ("your dot can decide when to pause and wake up to continue
work; you don't need a fixed schedule for every follow-up"): the AGENT arms the deadline with
the ``schedule_wake`` tool, the session's owning driver fires it once ``fires_at`` passes, and
the session re-enters its loop with zero external input instead of sleeping forever.

Session-scoped and in-process (the owning CLI / TUI session-owner / gateway must be running;
durable cross-process scheduling stays ``hermes cron``). State lives in SessionDB ``state_meta``
under ``wake:<session_id>`` like ``heartbeat:``/``loop:``. Drivers:

* classic CLI - ``CLILoopsMixin._maybe_fire_wake`` (idle hook);
* TUI / Desktop / dashboard - ``tui_gateway/session_notifications.py::_maybe_fire_tui_wake``;
* messaging gateway - ``gateway/run_goals.py::_wake_watcher`` for wakes armed inside a routed chat
  (the tool captures the chat route at arm time, exactly like ``/loop``).

Invariants (mirrors heartbeat.py): injection is a plain user message rendered through
``WAKE_PROMPT_TEMPLATE`` - the rendered text starts with ``[``, so a model-authored prompt can
never be dispatched as a slash/``!`` command; no system-prompt mutation or toolset swap, so prompt
caching stays intact; the wake is one-shot (consumed on fire, re-armed only by the agent); a real
user message always wins (fires only into an idle session with an empty input queue); and a
per-session fire budget (``wake.max_fires``, default 100, 0 = unlimited) is the deterministic
backstop against a model that re-arms itself forever.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_WAKE_PREFIX = "wake:"

DEFAULT_MAX_FIRES = 100  # per session, carried across re-arms; 0 = unlimited (config: wake.max_fires)

WAKE_PROMPT_TEMPLATE = (
    "[Wake - one-shot instruction you scheduled for yourself{budget}]\n{prompt}\n\n"
    "If nothing needs doing yet, say so briefly and stop. Re-arm schedule_wake only while "
    "work is genuinely outstanding."
)


def max_fires() -> int:
    """``wake.max_fires`` from config (clamped >= 0); ``DEFAULT_MAX_FIRES`` on any bad value."""
    try:
        from hermes_cli.config import load_config

        section = (load_config() or {}).get("wake") or {}
        return max(0, int(section.get("max_fires", DEFAULT_MAX_FIRES)))
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        logger.debug("wake: config read failed (%s); using default budget", exc)
        return DEFAULT_MAX_FIRES


@dataclass
class WakeState:
    """Serializable per-session one-shot wake. ``armed`` is False once the wake has fired (the row
    is kept so ``fire_count`` survives re-arms); ``route`` is the gateway chat the wake was armed
    from (empty for CLI/TUI-owned sessions)."""

    prompt: str
    fires_at: float
    armed: bool = True
    fire_count: int = 0
    created_at: float = 0.0
    route: dict[str, str] = field(default_factory=dict)
    # Independent keyed one-shot reminders the user set (``/loop remind``), riding on the same row so
    # compression carries them with the wake. Each: id, prompt, fires_at, created_at, status
    # (armed | fired | cancelled), done_at. ``next_reminder`` keeps ids unique for the session.
    reminders: list[dict[str, Any]] = field(default_factory=list)
    next_reminder: int = 1

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> WakeState:
        d = json.loads(raw)
        route = d.get("route")
        return cls(
            prompt=str(d.get("prompt", "")),
            fires_at=float(d.get("fires_at", 0.0)),
            armed=bool(d.get("armed", True)),
            fire_count=int(d.get("fire_count") or 0),
            created_at=float(d.get("created_at") or 0.0),
            route=dict(route) if isinstance(route, dict) else {},
            reminders=[dict(r) for r in d.get("reminders") or [] if isinstance(r, dict)],
            next_reminder=int(d.get("next_reminder") or 1),
        )

    def is_due(self, now: Optional[float] = None) -> bool:
        return self.armed and bool(self.prompt) and (time.time() if now is None else now) >= self.fires_at

    def render_prompt(self, limit: int) -> str:
        budget = f" ({self.fire_count}/{limit})" if limit else ""
        return WAKE_PROMPT_TEMPLATE.format(budget=budget, prompt=self.prompt)


def route_is_gateway_chat(route: Optional[dict[str, str]]) -> bool:
    """A wake armed inside a messaging chat carries ``platform`` + ``chat_id``; the gateway's
    ``_wake_watcher`` owns those, CLI/TUI drivers skip them (and vice versa)."""
    route = route or {}
    return bool(route.get("platform") and route.get("chat_id"))


def _get_session_db() -> Optional[Any]:
    """Persistence goes through the goals module's per-HERMES_HOME cached SessionDB (one shared connection)."""
    try:
        from hermes_cli.goals.manager import _get_session_db as _goals_db

        return _goals_db()
    except Exception:  # health: allow BLE001 -- SessionDB bootstrap boundary; the heartbeat/loop twins degrade to no-op the same way
        logger.debug("wake: SessionDB bootstrap failed", exc_info=True)
        return None


def _parse(raw: Any, session_id: str) -> Optional[WakeState]:
    try:
        return WakeState.from_json(raw) if raw else None
    except (ValueError, TypeError, KeyError) as exc:
        logger.warning("wake: could not parse stored wake for %s: %s", session_id, exc)
        return None


def load_wake(session_id: str) -> Optional[WakeState]:
    db = _get_session_db() if session_id else None
    if db is None:
        return None
    try:
        raw = db.state_meta.get(_WAKE_PREFIX + session_id)
    except Exception:  # health: allow BLE001 -- sqlite read boundary (OperationalError, closed db); a wake must never crash the idle loop
        logger.debug("wake: get_meta failed", exc_info=True)
        return None
    return _parse(raw, session_id)


def save_wake(session_id: str, state: WakeState) -> None:
    if not session_id:
        return
    db = _get_session_db()
    if db is None:
        from hermes_cli.goals.manager import _warn_dropped_write

        _warn_dropped_write("wake", "wake", session_id)
        return
    try:
        db.state_meta.set(_WAKE_PREFIX + session_id, state.to_json())
    except Exception:  # health: allow BLE001 -- sqlite write boundary; same contract as save_heartbeat
        logger.debug("wake: set_meta failed", exc_info=True)


def clear_wake(session_id: str) -> None:
    if not session_id:
        return
    db = _get_session_db()
    if db is None:
        return
    try:
        db.state_meta.set(_WAKE_PREFIX + session_id, "")
    except Exception:  # health: allow BLE001 -- sqlite write boundary; same contract as save_heartbeat
        logger.debug("wake: clear failed", exc_info=True)


def store_has_armed_wake(db: Any) -> bool:
    """True when *db* holds an ARMED ``wake:*`` row - or one that cannot be parsed (unknown, so the
    caller keeps its full scan). Read errors propagate: "unavailable" is the caller's call."""
    for entry in db.state_meta.list_prefix(_WAKE_PREFIX):
        key, raw = entry.key, entry.value
        if not raw:
            continue
        state = _parse(raw, key[len(_WAKE_PREFIX):])
        if state is None or state.armed:
            return True
    return False


def list_armed_wakes() -> list[tuple[str, WakeState]]:
    """``[(session_id, WakeState), ...]`` for every ARMED wake in the current store; ``[]`` on DB error."""
    db = _get_session_db()
    if db is None:
        return []
    out: list[tuple[str, WakeState]] = []
    try:
        rows = [(e.key, e.value) for e in db.state_meta.list_prefix(_WAKE_PREFIX)]
    except Exception:  # health: allow BLE001 -- sqlite read boundary on the gateway watcher's scan; empty list = retry next tick
        logger.debug("wake: list_meta_prefix failed", exc_info=True)
        return []
    for key, raw in rows:
        sid = key[len(_WAKE_PREFIX):]
        state = _parse(raw, sid) if sid and raw else None
        if state is not None and state.armed:
            out.append((sid, state))
    return out


class WakeBudgetExhausted(ValueError):
    """The session has used its ``wake.max_fires`` budget; re-arming needs a human decision."""


def schedule_wake(
    session_id: str, prompt: str, fires_at: float, *, route: Optional[dict[str, str]] = None,
) -> WakeState:
    """Arm a one-shot wake for ``session_id``; replaces any wake already armed (latest wins). The
    fire budget is per session and survives re-arms: once ``fire_count`` reaches ``wake.max_fires``
    the call raises :class:`WakeBudgetExhausted` instead of arming the (N+1)th wake."""
    prompt = (prompt or "").strip()
    if not prompt:
        raise ValueError("wake prompt is empty")
    previous = load_wake(session_id)
    fired = previous.fire_count if previous is not None else 0
    limit = max_fires()
    if limit and fired >= limit:
        raise WakeBudgetExhausted(
            f"this session has fired {fired} self-scheduled wakes, the wake.max_fires budget ({limit}); "
            "ask the user to raise it or to set a /heartbeat before arming another"
        )
    state = WakeState(
        prompt=prompt, fires_at=float(fires_at), armed=True, fire_count=fired, created_at=time.time(),
        route={k: str(v) for k, v in (route or {}).items() if v},
        reminders=previous.reminders if previous is not None else [],
        next_reminder=previous.next_reminder if previous is not None else 1,
    )
    save_wake(session_id, state)
    return state


def due_wake_prompt(session_id: str, now: Optional[float] = None) -> Optional[str]:
    """Return the rendered prompt if the wake deadline passed, consuming the wake (one-shot), else None.

    The fire is recorded BEFORE the caller queues the prompt: like heartbeat's claim-first
    ``due_prompt``, a consumed wake may be lost only on a crash, never double-fired into two
    turns. A driver whose dispatch never started a turn calls :func:`abandon_wake_fire`.
    """
    state = load_wake(session_id)
    if state is None or not state.is_due(now):
        return None
    state.armed = False
    state.fire_count += 1
    save_wake(session_id, state)
    return state.render_prompt(max_fires())


def abandon_wake_fire(session_id: str) -> bool:
    """Rewind the fire recorded by the last :func:`due_wake_prompt` whose turn never started, so the
    wake stays armed for the next poll instead of being silently consumed. Skipped (False) when the
    agent re-armed in between (the row is armed again) - that newer deadline wins."""
    state = load_wake(session_id)
    if state is None or state.armed or state.fire_count <= 0:
        return False
    state.armed = True
    state.fire_count -= 1
    save_wake(session_id, state)
    return True


def migrate_wake_to_session(old_session_id: str, new_session_id: str) -> bool:
    """Carry a wake across a compression-driven session rotation (copy to child, clear parent,
    never raise). Same shape as ``heartbeat.migrate_heartbeat_to_session``: without this the
    deadline is stranded on the dead session id exactly when the issue's compaction case would
    need it. The fired-but-unarmed row migrates too so the fire budget follows the session."""
    if not old_session_id or not new_session_id or old_session_id == new_session_id:
        return False
    try:
        state = load_wake(old_session_id)
        if state is None or load_wake(new_session_id) is not None:
            return False
        save_wake(new_session_id, state)
        clear_wake(old_session_id)
        return True
    except Exception:  # health: allow BLE001 -- compression must never fail on wake bookkeeping; same contract as migrate_heartbeat_to_session
        logger.debug("wake: migrate failed", exc_info=True)
        return False


# --- keyed reminders: several independent one-shots beside the session's single /loop ---------------

MAX_ARMED_REMINDERS = 20  # per session; a list longer than this is a cron job, not a reminder
_KEEP_FINISHED_REMINDERS = 10  # fired/cancelled rows kept for the list, oldest dropped first

REMINDER_PROMPT_TEMPLATE = "[Reminder {id} - set {ago} ago]\n{prompt}"


def _age(seconds: float) -> str:
    from hermes_cli.loops import format_interval

    return format_interval(max(0, int(seconds)))


def add_reminder(session_id: str, prompt: str, fires_at: float, now: Optional[float] = None) -> dict[str, Any]:
    """Arm one more independent reminder; never touches the session's /loop or other reminders."""
    prompt = (prompt or "").strip()
    if not session_id or not prompt:
        raise ValueError("a reminder needs a session and some text")
    now = time.time() if now is None else now
    state = load_wake(session_id) or WakeState(prompt="", fires_at=0.0, armed=False, created_at=now)
    if sum(r.get("status") == "armed" for r in state.reminders) >= MAX_ARMED_REMINDERS:
        raise ValueError(f"{MAX_ARMED_REMINDERS} reminders are already pending; cancel one first")
    reminder = {"id": f"r{state.next_reminder}", "prompt": prompt, "fires_at": float(fires_at),
                "created_at": now, "status": "armed", "done_at": 0.0}
    state.next_reminder += 1
    state.reminders.append(reminder)
    save_wake(session_id, state)
    return reminder


def list_reminders(session_id: str) -> list[dict[str, Any]]:
    state = load_wake(session_id)
    return list(state.reminders) if state is not None else []


def _finish(state: WakeState, reminder: dict[str, Any], status: str, now: float) -> None:
    reminder["status"], reminder["done_at"] = status, now
    finished = [r for r in state.reminders if r.get("status") != "armed"]
    for stale in finished[:-_KEEP_FINISHED_REMINDERS]:
        state.reminders.remove(stale)


def cancel_reminder(session_id: str, reminder_id: str, now: Optional[float] = None) -> Optional[dict[str, Any]]:
    """Cancel one pending reminder by id; None when it is unknown or no longer pending."""
    state = load_wake(session_id)
    key = (reminder_id or "").strip().lower()
    match = next((r for r in (state.reminders if state else []) if r.get("id") == key), None)
    if state is None or match is None or match.get("status") != "armed":
        return None
    _finish(state, match, "cancelled", time.time() if now is None else now)
    save_wake(session_id, state)
    return match


def due_reminder_prompt(session_id: str, now: Optional[float] = None) -> Optional[str]:
    """Consume the EARLIEST due reminder and return its rendered prompt, else None.

    One per call, so reminders that came due together still enter the session one idle turn at a
    time. Claim-first like :func:`due_wake_prompt`: marked fired before the caller queues it, so a
    reminder can never fire twice."""
    now = time.time() if now is None else now
    state = load_wake(session_id)
    due = [r for r in (state.reminders if state else []) if r.get("status") == "armed"
           and float(r.get("fires_at") or 0) <= now]
    if state is None or not due:
        return None
    reminder = min(due, key=lambda r: float(r.get("fires_at") or 0))
    _finish(state, reminder, "fired", now)
    save_wake(session_id, state)
    return REMINDER_PROMPT_TEMPLATE.format(id=reminder["id"], ago=_age(now - float(reminder["created_at"])),
                                           prompt=reminder["prompt"])


def _reminder_line(r: dict[str, Any], now: float) -> str:
    status = r.get("status")
    if status == "armed":
        when = f"fires in {_age(float(r['fires_at']) - now)}"
    else:
        when = f"{status} {_age(now - float(r.get('done_at') or now))} ago"
    return f"  {r['id']:<4} {when:<22} {r['prompt']}"


REMINDER_USAGE = ("Usage: /loop remind <delay> <text> · /loop reminders · /loop remind cancel <id>  "
                  "(reminders fire once and never replace the loop)")


def reminder_command(session_id: str, args: str, *, min_delay: int, now: Optional[float] = None) -> str:
    """``/loop remind ...`` / ``/loop reminders`` text for a surface whose idle driver fires reminders."""
    from hermes_cli.loops import format_interval, parse_interval_token

    now = time.time() if now is None else now
    words = (args or "").split(None, 1)
    verb = words[0].lower() if words else "list"
    rest = words[1].strip() if len(words) > 1 else ""
    if verb in {"list", "status"}:
        rows = list_reminders(session_id)
        if not rows:
            return "No reminders for this session. " + REMINDER_USAGE
        return "\n".join(["Reminders (this session):", *(_reminder_line(r, now) for r in rows)])
    if verb in {"cancel", "stop", "rm"}:
        done = cancel_reminder(session_id, rest, now)
        return (f"✓ Reminder {done['id']} cancelled: {done['prompt']}" if done
                else f"No pending reminder {rest or '(missing id)'}. See /loop reminders.")
    delay = parse_interval_token(verb)
    if delay is None or not rest:
        return REMINDER_USAGE
    delay = max(delay, min_delay)
    try:
        r = add_reminder(session_id, rest, now + delay, now)
    except ValueError as exc:
        return f"/loop remind: {exc}"
    return f"⏰ Reminder {r['id']} set: fires in {format_interval(delay)}: {r['prompt']}\n(the loop is unchanged)"


__all__ = [
    "DEFAULT_MAX_FIRES",
    "MAX_ARMED_REMINDERS",
    "REMINDER_PROMPT_TEMPLATE",
    "WAKE_PROMPT_TEMPLATE",
    "WakeBudgetExhausted",
    "WakeState",
    "abandon_wake_fire",
    "add_reminder",
    "cancel_reminder",
    "clear_wake",
    "due_reminder_prompt",
    "due_wake_prompt",
    "list_armed_wakes",
    "list_reminders",
    "load_wake",
    "max_fires",
    "migrate_wake_to_session",
    "reminder_command",
    "route_is_gateway_chat",
    "save_wake",
    "schedule_wake",
    "store_has_armed_wake",
]
