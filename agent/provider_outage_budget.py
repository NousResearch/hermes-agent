"""The durable budget of one provider outage, per chat and route.

The auto-recovery ladder (``agent/turn_recovery_autorecover.py``) parks a pending model step while its provider is
only temporarily away. Its cycle counter lives on the API call's ``TurnRetryState``, which a gateway restart loses.
This module keeps the outage's budget in the profile's store (``state_meta`` key
``provider_outage:<session_id>:<route digest>``, one JSON record), so it survives restarts and runs on the wall clock
(time Hermes was not running counts):

- ``first_outage_at``: when the first ladder cycle of this outage was charged; never rewritten.
- ``deadline_at``: ``first_outage_at`` + :data:`OUTAGE_DEADLINE_S` (1 hour). A cycle is charged only while
  ``now < deadline_at``; at or after it the record closes ``expired`` and the ladder stops.
- ``remaining_attempts``: ``agent.auto_recovery_cycles`` at the first charge, decremented in the store BEFORE the
  wait, so a process that dies mid-wait has already spent that attempt. A later boot does not refill it; only a new
  outage (below) starts a new count.
- ``last_attempt_at``: the latest charge. An open record with no charge for a whole budget window belongs to a past
  outage (its step was never resumed, or the chat moved to another route): the next failure opens a new record
  instead of reading as expired.

The key names the chat (``session_id``) and the route (provider, base URL, model): an outage on one route never
spends or blocks the budget of another route or another chat. A record closes when the route answers again
(``recovered``), when the person stops the turn (``stopped``: a Stop in the ladder wait, in the ordinary retry wait or
during the provider call), or when its deadline or attempts run out (``expired``,
``exhausted``). After ``recovered`` or ``stopped`` the next outage on that chat and route opens a new record; a
given-up record keeps refusing until the route answers or one more budget window has passed since the give-up, so no
boot loop can refill it. A gateway shutdown's interrupt is not a Stop: the record stays open for the step the next
boot resumes. After the wait the record is read again, so a deadline reached during the wait refuses the retry.

Writes are compare-and-set on the stored text (``StateMetaRepository.replace``); the first write of a key is an
upsert (one owner runs a chat's turns). Every store failure degrades to the in-memory ladder: it never fails a turn.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, replace
from typing import Any, Literal, Optional

from persistence.conversation.sessions import PROVIDER_OUTAGE_PREFIX

logger = logging.getLogger("agent.conversation_loop")

#: The outage budget: one hour of wall clock from the first charged cycle (time Hermes was not running counts).
OUTAGE_DEADLINE_S = 3600.0
_RECORD_VERSION = 1
_CAS_TRIES = 4
# The retry a capped wait releases lands this long before the deadline, so it is still inside the budget.
_DEADLINE_MARGIN_S = 1.0
# Per-turn memory of which routes this agent already settled, so a turn's responses read the store at most once per
# route. Scoped to the turn because another agent can own the same chat between turns and reopen the record.
_SEEN_ATTR = "_provider_outage_seen"
# Closes that mean the ladder gave up with the route still down (``recovered`` and ``stopped`` reopen at once).
_GAVE_UP = frozenset({"expired", "exhausted"})

Verdict = Literal["allowed", "expired", "exhausted", "stopped"]
CloseReason = Literal["recovered", "stopped", "expired", "exhausted"]


def _now() -> float:
    return time.time()


@dataclass(frozen=True, slots=True)
class OutageRoute:
    """The chat and the provider route a record belongs to."""

    session_id: str
    provider: str
    base_url: str
    model: str

    @property
    def key(self) -> str:
        digest = hashlib.sha256("\0".join((self.provider, self.base_url, self.model)).encode()).hexdigest()[:16]
        return f"{PROVIDER_OUTAGE_PREFIX}{self.session_id}:{digest}"

    def fields(self) -> dict[str, str]:
        return {"provider": self.provider, "base_url": self.base_url, "model": self.model}


@dataclass(frozen=True, slots=True)
class OutageRecord:
    """One stored outage; ``closed_reason`` is None while the outage is open."""

    first_outage_at: float
    deadline_at: float
    total_attempts: int
    remaining_attempts: int
    last_attempt_at: Optional[float] = None
    closed_at: Optional[float] = None
    closed_reason: Optional[str] = None

    @property
    def attempt(self) -> int:
        """The 1-based number of the latest charged attempt."""
        return self.total_attempts - self.remaining_attempts

    def encode(self, route: OutageRoute) -> str:
        return json.dumps({
            "v": _RECORD_VERSION, "session_id": route.session_id, "route": route.fields(),
            "first_outage_at": self.first_outage_at, "deadline_at": self.deadline_at,
            "total_attempts": self.total_attempts, "remaining_attempts": self.remaining_attempts,
            "last_attempt_at": self.last_attempt_at, "closed_at": self.closed_at, "closed_reason": self.closed_reason,
        }, sort_keys=True, separators=(",", ":"))


def _stamp(value: Any) -> float:
    """A stored wall-clock time. One the local clock cannot represent (non-finite, or past the platform's range)
    raises here, so the record reads as unreadable instead of failing the refusal notice that formats it."""
    stamp = float(value)
    time.localtime(stamp)
    return stamp


def decode(raw: Optional[str], route: OutageRoute) -> Optional[OutageRecord]:
    """The stored record of ``route``, or None when absent, unreadable or written for another chat or route."""
    if not raw:
        return None
    try:
        data = json.loads(raw)
        if (data.get("v") != _RECORD_VERSION or data.get("session_id") != route.session_id
                or data.get("route") != route.fields()):
            return None
        return OutageRecord(
            first_outage_at=_stamp(data["first_outage_at"]), deadline_at=_stamp(data["deadline_at"]),
            total_attempts=int(data["total_attempts"]), remaining_attempts=int(data["remaining_attempts"]),
            last_attempt_at=None if data.get("last_attempt_at") is None else _stamp(data["last_attempt_at"]),
            closed_at=None if data.get("closed_at") is None else _stamp(data["closed_at"]),
            closed_reason=data.get("closed_reason"))
    except (AttributeError, KeyError, OSError, OverflowError, TypeError, ValueError):
        logger.warning("Ignoring an unreadable provider-outage record for session %s", route.session_id)
        return None


@dataclass(frozen=True, slots=True)
class OutageCharge:
    """What one charge decided, with the record as it now stands."""

    verdict: Verdict
    record: OutageRecord
    route: OutageRoute

    @property
    def allowed(self) -> bool:
        return self.verdict == "allowed"

    def capped_wait(self, wait_s: float, now: Optional[float] = None) -> float:
        """``wait_s``, shortened so the retry it releases still lands before the deadline."""
        left = self.record.deadline_at - (_now() if now is None else now) - _DEADLINE_MARGIN_S
        return max(0.0, min(wait_s, left))

    def refusal_notice(self) -> str:
        since = time.strftime("%H:%M", time.localtime(self.record.first_outage_at))
        if self.verdict == "expired":
            return (f"⏳ Automatic recovery stopped — the provider has been unavailable since {since} and the "
                    f"{OUTAGE_DEADLINE_S / 60:g}-minute outage budget ran out.")
        if self.verdict == "stopped":
            return "⏳ Automatic recovery stopped — the wait was cancelled."
        return (f"⏳ Automatic recovery gave up after {self.record.total_attempts} cycles — the provider is still "
                f"unavailable (since {since}).")


def _is_past_outage(record: OutageRecord, now: float) -> bool:
    """An open record with no charge for a whole budget window: its outage is not the one failing now."""
    last = record.first_outage_at if record.last_attempt_at is None else record.last_attempt_at
    return record.closed_reason is None and now - last >= OUTAGE_DEADLINE_S


def _gave_up_until(record: OutageRecord) -> float:
    """Until when a given-up outage keeps refusing: one budget window after the give-up."""
    return (record.deadline_at if record.closed_at is None else record.closed_at) + OUTAGE_DEADLINE_S


class _UnusableStore(TypeError):
    """The repository answered something other than the stored text (or None): it is not a usable store."""


def _read(meta: Any, key: str) -> Optional[str]:
    raw = meta.get(key)
    if raw is not None and not isinstance(raw, str):
        raise _UnusableStore(type(raw).__name__)
    return raw


def _write(meta: Any, key: str, raw: Optional[str], value: str) -> bool:
    if raw is None:
        meta.set(key, value)
        return True
    return bool(meta.replace(key, raw, value))


def charge(meta: Any, route: OutageRoute, *, total: int, now: Optional[float] = None) -> Optional[OutageCharge]:
    """Charge one ladder attempt to ``route``'s open outage, opening it when none is open. Refuses (and closes the
    record) at or after the deadline or with no attempts left. None when another writer kept winning the race."""
    now = _now() if now is None else now
    for _ in range(_CAS_TRIES):
        raw = _read(meta, route.key)
        record = decode(raw, route)
        if record is not None and record.closed_reason in _GAVE_UP and now < _gave_up_until(record):
            # Gave up without the route ever answering: no boot refills it until the route recovers or a
            # whole budget window has passed since the give-up.
            return OutageCharge("expired" if record.closed_reason == "expired" else "exhausted", record, route)
        if record is None or record.closed_reason is not None or _is_past_outage(record, now):
            record = OutageRecord(first_outage_at=now, deadline_at=now + OUTAGE_DEADLINE_S,
                                  total_attempts=max(int(total), 0), remaining_attempts=max(int(total), 0))
        verdict: Verdict
        if now >= record.deadline_at:
            verdict, updated = "expired", replace(record, closed_at=now, closed_reason="expired")
        elif record.remaining_attempts <= 0:
            verdict, updated = "exhausted", replace(record, closed_at=now, closed_reason="exhausted")
        else:
            verdict = "allowed"
            updated = replace(record, remaining_attempts=record.remaining_attempts - 1, last_attempt_at=now)
        if _write(meta, route.key, raw, updated.encode(route)):
            return OutageCharge(verdict, updated, route)
    return None


def recheck(meta: Any, charged: OutageCharge, *, now: Optional[float] = None) -> Optional[OutageCharge]:
    """After the wait: the refusal that now stands against the charged retry (the deadline passed, or another writer
    closed the record meanwhile), else None. An unreadable store still refuses at the charged record's deadline: a
    late wakeup (scheduler delay, a suspended process) must not carry the retry past it."""
    now = _now() if now is None else now
    try:
        raw = _read(meta, charged.route.key)
    except Exception:
        logger.debug("provider-outage recheck failed", exc_info=True)
        raw = None
    record = decode(raw, charged.route)
    if record is not None and record.first_outage_at != charged.record.first_outage_at:
        record = None  # another outage replaced this one: only the charged record's own deadline applies
    if record is not None and record.closed_reason is not None:
        if record.closed_reason == "recovered":
            return None  # the route answered meanwhile: the retry is welcome
        verdict: Verdict = "stopped" if record.closed_reason == "stopped" else (
            "exhausted" if record.closed_reason == "exhausted" else "expired")
        return OutageCharge(verdict, record, charged.route)
    current = record or charged.record
    if now >= current.deadline_at:
        expired = replace(current, closed_at=now, closed_reason="expired")
        try:
            if record is not None and raw is not None:
                meta.replace(charged.route.key, raw, expired.encode(charged.route))
        except Exception:
            logger.warning("Could not close the expired provider outage of session %s; the next charge closes it",
                           charged.route.session_id, exc_info=True)
        return OutageCharge("expired", expired, charged.route)
    return None


def close(meta: Any, route: OutageRoute, reason: CloseReason, *, now: Optional[float] = None) -> bool:
    """Close ``route``'s open outage with ``reason`` (``recovered`` also ends a given-up one); False when none is."""
    now = _now() if now is None else now
    for _ in range(_CAS_TRIES):
        raw = _read(meta, route.key)
        record = decode(raw, route)
        if raw is None or record is None:
            return False
        if record.closed_reason is not None and not (reason == "recovered" and record.closed_reason in _GAVE_UP):
            return False
        if meta.replace(route.key, raw, replace(record, closed_at=now, closed_reason=reason).encode(route)):
            return True
    return False


def close_spent(meta: Any, route: OutageRoute, *, now: Optional[float] = None) -> Optional[OutageCharge]:
    """Give up ``route``'s open outage when it has no attempts left or its deadline passed, as the next charge would: a
    call that reaches its own cycle cap stops before charging, and the refusal window must still run from this give-up.
    None when no open record of the current outage is spent or expired."""
    now = _now() if now is None else now
    for _ in range(_CAS_TRIES):
        raw = _read(meta, route.key)
        record = decode(raw, route)
        if (raw is None or record is None or record.closed_reason is not None
                or (record.remaining_attempts > 0 and now < record.deadline_at) or _is_past_outage(record, now)):
            return None
        verdict: Verdict = "expired" if now >= record.deadline_at else "exhausted"
        updated = replace(record, closed_at=now, closed_reason=verdict)
        if meta.replace(route.key, raw, updated.encode(route)):
            return OutageCharge(verdict, updated, route)
    return None


# ── The agent seam ───────────────────────────────────────────────────────────────────────────


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def route_for(agent: Any) -> Optional[OutageRoute]:
    """The agent's current chat and route, or None without a session id."""
    session_id = _text(getattr(agent, "session_id", None))
    if not session_id:
        return None
    return OutageRoute(session_id=session_id, provider=_text(getattr(agent, "provider", None)),
                       base_url=_text(getattr(agent, "base_url", None)), model=_text(getattr(agent, "model", None)))


def state_meta(agent: Any) -> Any:
    """The agent's store ``state_meta`` repository, or None (no store: the ladder stays in memory)."""
    from persistence.housekeeping.state_meta import StateMetaRepository
    meta = getattr(getattr(agent, "persistence", None), "state_meta", None)
    return meta if isinstance(meta, StateMetaRepository) else None


def _seen(agent: Any) -> dict[str, bool]:
    try:
        state = vars(agent)
    except TypeError:  # no instance dict: nothing is remembered, each response reads the store
        return {}
    turn_id = state.get("_current_turn_id")
    cached = state.get(_SEEN_ATTR)
    if cached is None or cached[0] != turn_id:
        cached = state[_SEEN_ATTR] = (turn_id, {})
    return cached[1]


def charge_for_agent(agent: Any, total: int) -> Optional[OutageCharge]:
    """Charge the agent's current route one attempt; None when the durable store is unavailable."""
    route, meta = route_for(agent), state_meta(agent)
    if route is None or meta is None:
        return None
    try:
        charged = charge(meta, route, total=total)
    except _UnusableStore:
        return None
    except Exception:
        logger.warning("Provider-outage budget unavailable for session %s; the ladder runs in memory",
                       route.session_id, exc_info=True)
        return None
    if charged is not None:
        _seen(agent)[route.key] = True  # open or given up: the route's next answer closes it
    return charged


def close_spent_for_agent(agent: Any) -> Optional[OutageCharge]:
    """Give up the agent's route's spent open outage; None when there is none or the store is unavailable."""
    route, meta = route_for(agent), state_meta(agent)
    if route is None or meta is None:
        return None
    try:
        spent = close_spent(meta, route)
    except _UnusableStore:
        return None
    except Exception:
        logger.warning("Could not give up the spent provider outage of session %s; the next charge closes it",
                       route.session_id, exc_info=True)
        return None
    if spent is not None:
        _seen(agent)[route.key] = True  # given up: the route's next answer closes it
    return spent


def recheck_for_agent(agent: Any, charged: OutageCharge) -> Optional[OutageCharge]:
    meta = state_meta(agent)
    return None if meta is None else recheck(meta, charged)


def _close_for_agent(agent: Any, reason: CloseReason, *, settle_on_miss: bool, failure: str) -> None:
    """Close the agent's route's outage with ``reason``, reading the store at most once per route per turn:
    the route is marked settled after a close, and also after a miss when ``settle_on_miss``."""
    route = route_for(agent)
    if route is None:
        return
    seen = _seen(agent)
    if seen.get(route.key) is False:
        return
    meta = state_meta(agent)
    if meta is None:
        return
    try:
        closed = close(meta, route, reason)
    except _UnusableStore:
        return
    except Exception:
        logger.warning("Could not close the provider outage of session %s %s", route.session_id, failure,
                       exc_info=True)
        return
    if closed or settle_on_miss:
        seen[route.key] = False


def close_on_user_stop(agent: Any) -> None:
    """The person stopped the turn: its route's open outage closes durably, so the chat's next request gets a fresh
    budget (a given-up one still waits for the route's answer). Called only for a Stop, so a shutdown's or watchdog's
    interrupt leaves the record open for the next boot."""
    _close_for_agent(agent, "stopped", settle_on_miss=False,
                     failure="after a Stop; the next request continues its budget")


def note_model_response(agent: Any) -> None:
    """A model response arrived on the agent's route: close its open outage (``recovered``). Reads the store once per
    route per turn; a record a previous process left open is closed by the first response after the restart."""
    _close_for_agent(agent, "recovered", settle_on_miss=True,
                     failure="after the route answered; it stays open until the next response")
