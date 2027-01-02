"""One shared view of a provider's rate limit for every agent of this process.

Agents using the same login, endpoint and model share a *lane*. A lane does nothing until the provider refuses a
request for its rate (a 429): no wait, no spacing. After a refusal the whole lane pauses for what the provider asked
(``Retry-After``), or for a short growing pause when it named none, then reopens at the rate it was just seen to
accept and speeds up with every accepted request. The rate is learned from replies only; there is no table of
vendor limits. A lane that has gone a minute without a refusal or a queue is forgotten.

While a lane queues, the user's own chat goes first, auxiliary calls next, background agents (subagents, cron) last;
inside a class the oldest call goes first, and a refused call keeps its place.

``providers.<id>.max_in_flight`` (unset by default) additionally caps the requests open at once to one provider.

Pacing never competes with the recoveries that leave the limited login: an agent that can rotate to another pool
credential or has a fallback model pending is not held here (:func:`_can_move`).

Everything is process-local. Another Hermes process on the same login is seen only through the refusals it causes.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import hashlib
import inspect
import itertools
import logging
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any, Optional

from agent.i18n import t

logger = logging.getLogger(__name__)

#: The window accepted requests are counted over: providers state their limits per minute.
WINDOW_S = 60.0
#: Pause after a refusal that names no wait: doubles per round with nothing accepted in between, up to the cap.
PAUSE_BASE_S, PAUSE_CAP_S = 2.0, 30.0
#: Share of the observed rate a lane reopens at, and the speed-up per accepted request (fast until refused again).
REOPEN_SHARE, RAMP_FAST, RAMP_SLOW = 0.9, 1.5, 1.01
RECENT_S = 5.0
#: Refused rounds (90 s of pauses) with nothing accepted after which the lane stops holding anyone: more than a full
#: minute window has passed, so the provider is not merely busy, and each call then gets its own refusals and fails as it would alone.
GIVE_UP_ROUNDS = 7
#: The same verdict once this long has passed since the provider last accepted anything.
GIVE_UP_S = 600.0
#: Refusals one call may collect without spending its attempts while others on the lane are being served.
SPARED_REFUSALS = 12
#: An auxiliary call has its own fallbacks and outer deadlines, so it queues only this long for the lane.
AUXILIARY_WAIT_S = 5.0

_POLL_S = 0.2
_NOTICE_EVERY_S = 30.0

USER, AUXILIARY, BACKGROUND = 0, 1, 2

_lock = threading.Lock()
_sequence = itertools.count()
_lanes: dict[str, _Lane] = {}
_waiting: list[Ticket] = []
_open_per_provider: dict[tuple[str, str], int] = {}
_next_due = 0.0
# Providers whose ``max_in_flight`` slot this context already holds: a call made from inside another call to the
# same provider is part of that request, and waiting for a second slot would deadlock at 1.
_held: contextvars.ContextVar[frozenset[tuple[str, str]]] = contextvars.ContextVar("request_pacing_held", default=frozenset())


@dataclass(eq=False)
class Ticket:
    """One provider request, from asking for its turn until the provider answered."""

    lane: _Lane
    owner: int
    priority: int
    order: int
    cap_key: Optional[tuple[str, str]] = None
    cap: int = 0
    paced: bool = True
    started: float = 0.0
    refused: bool = False
    open: bool = False
    granted: threading.Event = field(default_factory=threading.Event)

    @property
    def rank(self) -> tuple[int, int]:
        return self.priority, self.order


class _Lane:
    """What the replies to one login, endpoint and model have shown about its limit. Callers hold ``_lock``."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.starts: deque[Ticket] = deque()  # admitted in the last window, refused ones removed
        self.in_flight: set[Ticket] = set()
        self.rate = 0.0  # starts per second; 0 = unpaced
        self.open_at = 0.0
        self.pause = PAUSE_BASE_S  # what the current round waits
        self.last_start = self.last_refusal = self.last_wait = 0.0
        self.last_served: Optional[Ticket] = None  # the last agent request the provider accepted
        self.round_started = 0.0  # refusals of requests sent before this belong to a round already counted
        self.rounds = 0  # refused rounds since the provider last accepted a request
        self.first_refusal = 0.0  # of that streak
        self.limited_since = 0.0  # when the provider first refused since the lane was last forgotten
        self.settled = False  # refused again since pacing began: the rate is near the limit, ramp slowly
        self.sample: tuple[Ticket, ...] = ()  # what was sent in the window before the round began
        self.relearn = False  # the sample is read when the lane reopens, once the round's refusals are all in

    def _prune(self, now: float) -> None:
        while self.starts and self.starts[0].started < now - WINDOW_S:
            self.starts.popleft()

    def _given_up(self, now: float) -> bool:
        return self.rounds >= GIVE_UP_ROUNDS or (self.rounds >= 3 and now - self.first_refusal >= GIVE_UP_S)

    def holding(self, now: float) -> bool:
        """Whether this lane spaces or pauses requests at all right now."""
        if not self.last_refusal or self._given_up(now):
            return False
        if now - max(self.last_refusal, self.last_wait, self.open_at) > WINDOW_S:
            self.rate = self.rounds = 0
            self.last_refusal = self.first_refusal = self.limited_since = self.open_at = 0.0
            self.settled = self.relearn = False
            return False
        return True

    def due(self, now: float, priority: int) -> float:
        """When the next request may start; ``inf`` while the one probe of a silent lane is out. The user's own
        chat is one stream: it sits out the pause the provider asked for, never the spacing between agents."""
        if not self.holding(now):
            return now
        if now < self.open_at:
            return self.open_at
        if priority == USER:
            return now
        if self.relearn:
            self._learn()
        if not self.rate:
            return float("inf") if self.in_flight else now
        return max(now, self.last_start + 1.0 / self.rate)

    def _learn(self) -> None:
        self.relearn = False
        accepted = sum(not sent.refused for sent in self.sample)
        if not accepted:
            return  # nothing got through: one probe at a time until something does
        observed = accepted / WINDOW_S * REOPEN_SHARE
        if not self.settled:  # "come back in N seconds" also promises room for about one request every N seconds
            self.rate = max(observed, 1.0 / self.pause)
        else:  # once paced for a full window the count is close: only the pauses in it make it too low
            most = 2 * observed if self.round_started - self.limited_since >= WINDOW_S else self.rate
            self.rate = max(observed, min(self.rate * 0.7, most))
        logger.info("Provider rate limit on %s: resuming at %.1f requests/min (%d waiting)",
                    self.name, self.rate * 60, sum(w.lane is self for w in _waiting))

    def start(self, ticket: Ticket, now: float) -> None:
        self._prune(now)
        ticket.started = self.last_start = now
        self.starts.append(ticket)
        self.in_flight.add(ticket)

    def accept(self, ticket: Ticket, now: float) -> None:
        self.rounds = 0
        if ticket.priority != AUXILIARY:
            self.last_served = ticket
        if self.rate:
            # Only a rate the agents really use is proven: never more than twice the last seconds' actual starts.
            recent = sum(sent.started > now - RECENT_S for sent in self.starts) / RECENT_S
            ramp = RAMP_SLOW if self.settled else RAMP_FAST
            self.rate = max(self.rate, min(self.rate * ramp, 2 * recent))
        elif self.last_refusal and not self.relearn:
            self.sample, self.relearn = tuple(self.starts), True  # the probe of a silent lane got through

    def refuse(self, ticket: Ticket, wait: Optional[float], now: float) -> None:
        ticket.refused = True
        with contextlib.suppress(ValueError):
            self.starts.remove(ticket)
        if ticket.started > self.round_started:
            self.settled = self.settled or self.rate > 0
            self.first_refusal = now if not self.rounds else self.first_refusal
            self.limited_since = self.limited_since or now
            self.rounds += 1
            self._prune(now)
            self.round_started, self.sample, self.relearn = now, tuple(self.starts), True
            self.pause = wait or min(PAUSE_BASE_S * 2 ** (self.rounds - 1), PAUSE_CAP_S)
            self.open_at = max(self.open_at, now + self.pause)
        elif wait:
            self.open_at = max(self.open_at, now + wait)
        self.last_refusal = now


def _pump(now: float) -> None:
    """Start every waiting request whose lane and provider cap allow it, best rank first. Caller holds ``_lock``."""
    global _next_due
    _next_due = float("inf")
    held_lanes: set[_Lane] = set()
    full: set[tuple[str, str]] = set()
    for ticket in list(_waiting):
        lane = ticket.lane
        if ticket.cap_key in full or (ticket.paced and lane in held_lanes):
            continue
        if ticket.cap_key and _open_per_provider.get(ticket.cap_key, 0) >= ticket.cap:
            full.add(ticket.cap_key)
            continue
        due = lane.due(now, ticket.priority) if ticket.paced else now
        if due > now:
            held_lanes.add(lane)
            _next_due = min(_next_due, due)
            continue
        _waiting.remove(ticket)
        if ticket.cap_key:
            _open_per_provider[ticket.cap_key] = _open_per_provider.get(ticket.cap_key, 0) + 1
        ticket.open = True
        lane.start(ticket, now)
        ticket.granted.set()


def _enqueue(ticket: Ticket) -> bool:
    """Ask for a turn; True when the request may start at once (always, while nothing was refused or capped)."""
    now = time.monotonic()
    with _lock:
        _waiting.append(ticket)
        _waiting.sort(key=lambda w: w.rank)
        _pump(now)
        return ticket.open


def _poll(ticket: Ticket) -> float:
    """Start what is due and return how long ``ticket`` may sleep before looking again."""
    now = time.monotonic()
    with _lock:
        if ticket.open:
            return 0.0
        if ticket.paced:
            ticket.lane.last_wait = now
        if now >= _next_due:
            _pump(now)
        first = bool(_waiting) and _waiting[0] is ticket
        return min(_POLL_S, max(0.005, _next_due - now)) if first else _POLL_S


def _release(ticket: Ticket, *, accepted: bool = False) -> None:
    now = time.monotonic()
    with _lock:
        if ticket in _waiting:
            _waiting.remove(ticket)
        if not ticket.open:
            return
        ticket.open = False
        ticket.lane.in_flight.discard(ticket)
        if ticket.cap_key:
            left = _open_per_provider.get(ticket.cap_key, 1) - 1
            if left > 0:
                _open_per_provider[ticket.cap_key] = left
            else:
                _open_per_provider.pop(ticket.cap_key, None)
        if accepted:
            ticket.lane.accept(ticket, now)
        if _waiting:
            _pump(now)


def _lane_for(api_key: Any, base_url: Any, model: Any) -> _Lane:
    # A callable mints short-lived tokens for the endpoint's one login; each agent holds its own copy of it.
    secret = api_key if isinstance(api_key, str) else getattr(api_key, "__qualname__", type(api_key).__qualname__)
    key = hashlib.sha256("\0".join((secret, str(base_url or "").rstrip("/"), str(model or ""))).encode()).hexdigest()
    with _lock:
        lane = _lanes.get(key)
        if lane is None:
            if len(_lanes) >= 256:
                waited_for = {w.lane for w in _waiting}
                for old in [k for k, v in _lanes.items() if not v.in_flight and v not in waited_for]:
                    del _lanes[old]
            lane = _lanes[key] = _Lane(f"{model or 'model'} (login {key[:6]})")
        return lane


def _provider_cap(*names: Any) -> tuple[Optional[tuple[str, str]], int]:
    """``providers.<id>.max_in_flight`` of the active profile, for the first of ``names`` that has an entry."""
    from hermes_cli.config import load_config_readonly
    from hermes_cli.config_providers import find_provider_entry

    try:
        providers = (load_config_readonly() or {}).get("providers")
    except (OSError, TypeError, ValueError):
        logger.debug("max_in_flight unreadable; no cap", exc_info=True)
        return None, 0
    for name in dict.fromkeys(str(n or "").strip().lower().removeprefix("custom:") for n in names):
        stored, entry = find_provider_entry(providers, name)
        cap = entry.get("max_in_flight") if entry else None
        if isinstance(cap, int) and not isinstance(cap, bool) and cap > 0:
            from hermes_constants import get_hermes_home

            return (str(get_hermes_home()), str(stored)), cap
    return None, 0


def _can_move(agent: Any) -> bool:
    """Whether a refusal would send this agent to another login or model: then today's recovery runs untouched."""
    from agent.turn_recovery import _pool_may_recover_from_rate_limit

    return bool(agent._has_pending_fallback()) or _pool_may_recover_from_rate_limit(
        getattr(agent, "_credential_pool", None), getattr(agent, "model", None))


def _priority(agent: Any) -> int:
    background = int(getattr(agent, "_delegate_depth", 0) or 0) > 0 or getattr(agent, "platform", None) in (
        "subagent", "cron", "batch")
    return BACKGROUND if background else USER


def _announce(agent: Any, ticket: Ticket, waited: float) -> None:
    now = time.monotonic()
    with _lock:
        ahead = sum(w.lane is ticket.lane and w.rank < ticket.rank for w in _waiting)
        pause = ticket.lane.open_at - now if ticket.paced else 0.0
    if pause >= 1:
        notice = t("request_pacing.paused", seconds=round(pause), ahead=ahead)
    else:
        notice = t("request_pacing.waiting", ahead=ahead, waited=round(waited))
    agent._emit_diagnostic_wait(notice)


def _wait_turn(agent: Any, ticket: Ticket) -> float:
    from agent.turn_interrupt_exit import is_interrupt_requested

    began, announced = time.monotonic(), 0.0
    while (pause := _poll(ticket)) > 0:
        if is_interrupt_requested(agent):
            raise InterruptedError("Interrupted while waiting for the provider's rate limit")
        waited = time.monotonic() - began
        if waited >= 1.0 and (not announced or waited - announced >= _NOTICE_EVERY_S):
            announced = waited
            _announce(agent, ticket, waited)
        ticket.granted.wait(pause)
    # A long wait can outlive a short-lived key, as in the retry backoff.
    agent._adopt_nous_key_before_expiry()
    return time.monotonic() - began


@contextlib.contextmanager
def request_turn(agent: Any, retry: Any) -> Iterator[float]:
    """Hold one agent request's turn: wait for it when its lane is limited, give it back when the provider answered.
    Yields the seconds waited; raises ``InterruptedError`` when the turn is stopped or redirected while waiting."""
    cap_key, cap = _provider_cap(getattr(agent, "requested_provider", None), agent.provider)
    held = _held.get()
    if cap_key in held:
        cap_key, cap = None, 0
    order = getattr(retry, "pacing_order", None)
    retry.pacing_order = order = next(_sequence) if order is None else order
    lane = _lane_for(getattr(agent, "api_key", None), agent.base_url, agent.model)
    ticket = Ticket(lane, id(agent), _priority(agent), retry.pacing_order, cap_key, cap,
                    paced=not lane.last_refusal or not _can_move(agent))
    retry.pacing_ticket = ticket
    accepted = False
    token = _held.set(held | {cap_key}) if cap_key else None
    try:
        yield 0.0 if _enqueue(ticket) else _wait_turn(agent, ticket)
        accepted = True
    finally:
        if token is not None:
            _held.reset(token)
        _release(ticket, accepted=accepted)


def _asked_wait(error: Optional[BaseException], context: Any) -> Optional[float]:
    """Seconds the refusal asked for: its ``Retry-After``, else the reset time its text or body names."""
    from agent.credential_pool_timestamps import _parse_absolute_timestamp
    from agent.retry_utils import provider_retry_after_seconds

    declared = provider_retry_after_seconds(error) if error is not None else None
    reset_at = _parse_absolute_timestamp(context.get("reset_at")) if isinstance(context, dict) else None
    if declared is None and reset_at is not None and reset_at > time.time():
        return reset_at - time.time()
    return declared


def note_refusal(agent: Any, retry: Any, classified: Any, error: Optional[BaseException], context: Any) -> bool:
    """Tell the lane its request was refused for the rate. True when the call should simply queue again without
    spending one of its attempts: other agents on the lane are being served or are waiting with it."""
    from agent.error_classifier import FailoverReason, names_quota_exhaustion
    from agent.retry_utils import RETRY_AFTER_CAP_S

    ticket = retry.pacing_ticket
    if ticket is None or ticket.refused or not classified.retryable or classified.reason not in (
            FailoverReason.rate_limit, FailoverReason.upstream_rate_limit):
        return False
    wait = _asked_wait(error, context)
    spent = names_quota_exhaustion(str((context or {}).get("message") or "")) if wait is None else wait > RETRY_AFTER_CAP_S
    if spent:
        return False  # a plan allowance, not a busy minute
    stays = not _can_move(agent)
    now = time.monotonic()
    with _lock:
        lane = ticket.lane
        served = lane.last_served is not None and lane.last_served.owner != ticket.owner and (
            lane.last_served.started > ticket.started - RECENT_S)
        lane.refuse(ticket, wait, now)
        peers = any(w.lane is lane and w.owner != ticket.owner and w.priority != AUXILIARY
                    for w in itertools.chain(lane.in_flight, _waiting))
        spare = (stays and (served or peers) and lane.holding(now) and retry.pacing_spared < SPARED_REFUSALS)
        if spare:
            retry.pacing_spared += 1
        return spare


def _auxiliary_ticket(client: Any, model: Any, provider: Any) -> Ticket:
    cap_key, cap = _provider_cap(provider)
    if cap_key in _held.get():
        cap_key, cap = None, 0
    lane = _lane_for(getattr(client, "api_key", None), getattr(client, "base_url", None), model)
    return Ticket(lane, 0, AUXILIARY, next(_sequence), cap_key, cap)


def _overdue(ticket: Ticket, began: float) -> bool:
    """An auxiliary call that waited its share goes out unpaced; only a user-set cap still holds it."""
    now = time.monotonic()
    with _lock:
        if ticket.paced and (now - began >= AUXILIARY_WAIT_S or ticket.lane.open_at - now > AUXILIARY_WAIT_S):
            ticket.paced = False
            _pump(now)
        return ticket.open


def _settle_auxiliary(ticket: Ticket, error: Optional[BaseException]) -> None:
    _release(ticket, accepted=error is None)
    if isinstance(error, Exception):
        from agent.auxiliary_client import _ClassifiedAttempt
        from agent.auxiliary_rate_limit_backoff import rate_limit_retry_after
        from agent.retry_utils import RETRY_AFTER_CAP_S, _status_of, provider_error_source

        if isinstance(error, _ClassifiedAttempt):
            error = error.failure.error
        wait = rate_limit_retry_after(error)
        if _status_of(provider_error_source(error)) == 429 and (wait or 0.0) <= RETRY_AFTER_CAP_S:
            with _lock:
                ticket.lane.refuse(ticket, wait, time.monotonic())


def auxiliary(call: Any) -> Any:
    """Decorate ``call(client, kwargs, *, provider=...)`` so each auxiliary request takes its turn."""
    if inspect.iscoroutinefunction(call):
        @functools.wraps(call)
        async def paced_async(client: Any, kwargs: dict[str, Any], **options: Any) -> Any:
            async with auxiliary_turn_async(client, kwargs.get("model"), options.get("provider")):
                return await call(client, kwargs, **options)
        return paced_async

    @functools.wraps(call)
    def paced(client: Any, kwargs: dict[str, Any], **options: Any) -> Any:
        with auxiliary_turn(client, kwargs.get("model"), options.get("provider")):
            return call(client, kwargs, **options)
    return paced


@contextlib.contextmanager
def auxiliary_turn(client: Any, model: Any, provider: Any) -> Iterator[None]:
    """:func:`request_turn` for an auxiliary call (title, summary, vision): a short wait, then it goes anyway."""
    from tools.context import is_interrupted

    ticket, error = _auxiliary_ticket(client, model, provider), None
    try:
        if not _enqueue(ticket):
            began = time.monotonic()
            while not _overdue(ticket, began) and (pause := _poll(ticket)) > 0:
                if is_interrupted():
                    raise InterruptedError("Interrupted while waiting for the provider's rate limit")
                ticket.granted.wait(pause)
        yield
    except BaseException as exc:
        error = exc
        raise
    finally:
        _settle_auxiliary(ticket, error)


@contextlib.asynccontextmanager
async def auxiliary_turn_async(client: Any, model: Any, provider: Any) -> AsyncIterator[None]:
    """Async :func:`auxiliary_turn`; cancelling the task ends the wait."""
    ticket, error = _auxiliary_ticket(client, model, provider), None
    try:
        if not _enqueue(ticket):
            began = time.monotonic()
            while not _overdue(ticket, began) and (pause := _poll(ticket)) > 0:
                await asyncio.sleep(pause)
        yield
    except BaseException as exc:
        error = exc
        raise
    finally:
        _settle_auxiliary(ticket, error)


def reset_for_tests() -> None:
    with _lock:
        _lanes.clear()
        _waiting.clear()
        _open_per_provider.clear()
