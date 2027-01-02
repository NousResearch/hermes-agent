"""One shared view of a provider's rate limit for every agent of this process.

Agents using the same login, endpoint and model share a *lane*. A lane does nothing until the provider refuses a
request for its rate (a 429): no wait, no spacing. A pause the provider asked for (``Retry-After``) then holds the whole
lane. Background agents (subagents, cron) also sit out a short growing pause when it named none, and resume one after
another at the rate the lane was just seen to accept, faster with every accepted request. The user's own chat and the
auxiliary calls never wait for anything Hermes only guessed: they keep their own retry timing. The rate is learned
from replies only; there is no table of vendor limits. A lane without a refusal or a queue for a minute is forgotten.

While a lane queues, the user's own chat goes first, auxiliary calls next, background agents last; inside a class the
oldest call goes first, and a refused call keeps its place.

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
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Optional

from agent.error_classifier import FailoverReason
from agent.i18n import t

logger = logging.getLogger(__name__)

#: The window accepted requests are counted over: providers state their limits per minute.
WINDOW_S = 60.0
#: Background agents' pause after a refusal that names no wait: doubles per round with nothing accepted in between, up
#: to the cap, and starts over once nobody was refused for ``RECENT_S`` after it.
PAUSE_BASE_S, PAUSE_CAP_S = 2.0, 30.0
#: Share of the observed rate a lane reopens at, and the speed-up per accepted request (fast until refused again).
REOPEN_SHARE, RAMP_FAST, RAMP_SLOW = 0.9, 1.5, 1.01
RECENT_S = 5.0
#: Refused rounds with nothing accepted after which the lane stops holding anyone, once they span a full minute window:
#: the provider is not merely busy, and each call then gets its own refusals and fails as it would alone.
GIVE_UP_ROUNDS = 7
#: The same verdict after three rounds once this long has passed since the first of them.
GIVE_UP_S = 600.0
#: While others on the lane are served, refusals cost a call no attempt as long as all its waiting for them stays within
#: the longest pause the provider itself asked for plus this.
SPARE_MARGIN_S = 30.0
#: An auxiliary call has its own fallbacks and outer deadlines, so it queues only this long for the lane.
AUXILIARY_WAIT_S = 5.0

_POLL_S = 0.2
_NOTICE_EVERY_S = 15.0  # Keep activity ahead of the minimum 30s child inactivity timeout.

#: Where the wires put an answer: Chat Completions and Bedrock, Responses, Anthropic Messages.
_ANSWER_FIELDS = ("choices", "output", "output_text", "content")

_RATE_REASONS = (FailoverReason.rate_limit, FailoverReason.upstream_rate_limit)

USER, AUXILIARY, BACKGROUND = 0, 1, 2

_lock = threading.Lock()
_sequence = itertools.count()
_lanes: dict[str, _Lane] = {}
_waiting: list[Ticket] = []
_next_due = 0.0
# The agent whose request this context is part of: a mixture-of-agents call made for it waits only as long as it does.
_turn_agent: contextvars.ContextVar[Any] = contextvars.ContextVar("request_pacing_agent", default=None)


@dataclass(eq=False)
class Ticket:
    """One provider request, from asking for its turn until the provider answered."""

    lane: _Lane
    owner: int
    priority: int
    order: int
    provider: str = ""
    model: str = ""
    paced: bool = True
    started: float = 0.0
    waited: float = 0.0
    open: bool = False
    reply: Any = None  # what the provider answered, until it is judged
    wait: Optional[float] = None  # set once refused for the rate: the seconds it asked for, 0 when it named none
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
        self.asked_until = 0.0  # the part of it the provider asked for; the rest is a guess
        self.pause = PAUSE_BASE_S  # what the current round waits
        self.last_start = self.last_refusal = self.last_wait = 0.0
        self.last_served: Optional[Ticket] = None  # the last agent request the provider accepted
        self.round_started = 0.0  # refusals of requests sent before this belong to a round already counted
        self.rounds = 0  # refused rounds of the current burst: how far the guessed pause has grown
        self.streak = 0  # refused rounds since the provider last accepted anything, however far apart
        self.first_refusal = 0.0  # of that streak
        self.limited_since = 0.0  # when the provider first refused since the lane was last forgotten
        self.settled = False  # refused again since pacing began: the rate is near the limit, ramp slowly
        self.sample: tuple[Ticket, ...] = ()  # what was sent in the window before the round began
        self.relearn = False  # the sample is read when the lane reopens, once the round's refusals are all in

    def _prune(self, now: float) -> None:
        while self.starts and self.starts[0].started < now - WINDOW_S:
            self.starts.popleft()

    def _give_up_at(self) -> float:
        """When the queue opens because nothing was accepted for too long; ``inf`` while that is not in sight."""
        if self.streak >= GIVE_UP_ROUNDS:
            return self.first_refusal + WINDOW_S
        return self.first_refusal + GIVE_UP_S if self.streak >= 3 else float("inf")

    def holding(self, now: float) -> bool:
        """Whether this lane spaces or pauses requests at all right now."""
        if now - max(self.last_refusal, self.last_wait, self.open_at) > WINDOW_S:  # first: a given-up lane expires too
            self.rate = self.rounds = self.streak = 0
            self.last_refusal = self.limited_since = self.open_at = self.asked_until = 0.0
            self.settled = self.relearn = False
        return bool(self.last_refusal) and now < self._give_up_at()

    def due(self, now: float, priority: int) -> float:
        """When the next request may start; ``inf`` while the one probe of a silent lane is out. Guessed pauses
        and the spacing are for background agents: anyone else sits out only a pause the provider asked for."""
        if not self.holding(now):
            return now
        if priority != BACKGROUND:
            start = self.asked_until
        elif now < self.open_at:
            start = self.open_at
        else:
            if self.relearn:
                self._learn()
            start = self.last_start + 1.0 / self.rate if self.rate else float("inf") if self.in_flight else now
        return max(now, min(start, self._give_up_at()))

    def _learn(self) -> None:
        self.relearn = False
        accepted = sum(sent.wait is None for sent in self.sample)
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
        self.rounds = self.streak = 0
        if ticket.priority != AUXILIARY:
            self.last_served = ticket
        if self.rate:
            # Only a rate the agents really use is proven: never more than twice the last seconds' actual starts.
            recent = sum(sent.started > now - RECENT_S for sent in self.starts) / RECENT_S
            ramp = RAMP_SLOW if self.settled else RAMP_FAST
            self.rate = max(self.rate, min(self.rate * ramp, 2 * recent))
        elif self.last_refusal and not self.relearn:
            self.sample, self.relearn = tuple(self.starts), True  # the probe of a silent lane got through

    def refuse(self, ticket: Ticket, now: float) -> None:
        wait = ticket.wait
        with contextlib.suppress(ValueError):
            self.starts.remove(ticket)
        if now - max(self.last_refusal, self.open_at) > RECENT_S:
            self.rounds = 0
        if wait:
            self.asked_until = max(self.asked_until, now + wait)
        # A chat retrying on its own timing tells a limited lane nothing new: it must not keep the agents waiting.
        if ticket.started > self.round_started and (wait or ticket.priority == BACKGROUND or not self.last_refusal):
            self.settled = self.settled or self.rate > 0
            self.first_refusal = self.first_refusal if self.streak else now
            self.limited_since = self.limited_since or now
            self.rounds += 1
            self.streak += 1
            self._prune(now)
            self.round_started, self.sample, self.relearn = now, tuple(self.starts), True
            self.pause = wait or min(PAUSE_BASE_S * 2 ** (self.rounds - 1), PAUSE_CAP_S)
            self.open_at = max(self.open_at, now + self.pause)
        elif wait:
            self.open_at = max(self.open_at, now + wait)
        self.last_refusal = now


def _pump(now: float) -> None:
    """Start every waiting request whose lane allows it, best rank first. Caller holds ``_lock``."""
    global _next_due
    _next_due = float("inf")
    held_lanes: set[_Lane] = set()
    for ticket in list(_waiting):
        lane = ticket.lane
        if ticket.paced and lane in held_lanes:
            continue
        due = lane.due(now, ticket.priority) if ticket.paced else now
        if due > now:
            held_lanes.add(lane)
            _next_due = min(_next_due, due)
            continue
        _waiting.remove(ticket)
        ticket.open = True
        lane.start(ticket, now)
        ticket.granted.set()


def _enqueue(ticket: Ticket) -> bool:
    """Ask for a turn; True when the request may start at once (always, while nothing was refused)."""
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
    """Free the turn and record its outcome in one step: nobody goes out on a refusal the lane has not heard of."""
    now = time.monotonic()
    with _lock:
        if ticket in _waiting:
            _waiting.remove(ticket)
        ticket.open = False
        ticket.lane.in_flight.discard(ticket)
        if ticket.wait is not None:
            ticket.lane.refuse(ticket, now)
        elif accepted:
            ticket.lane.accept(ticket, now)
        if _waiting:
            _pump(now)


def _judge(reply: Any) -> tuple[bool, Optional[Exception]]:
    """Whether ``reply`` is an answer, and the provider error it delivered under HTTP 200 instead."""
    from agent.auxiliary_call_outcome import _EmbeddedProviderError, embedded_provider_error
    from agent.turn_recovery_codex import _CodexSoftFailure, _codex_soft_failure_error

    if str(getattr(reply, "status", "") or "").strip().lower() in {"failed", "cancelled"}:
        return False, _CodexSoftFailure(_codex_soft_failure_error(reply))
    if any(reply.get(name) if isinstance(reply, dict) else getattr(reply, name, None) for name in _ANSWER_FIELDS):
        return True, None
    error = embedded_provider_error(reply)
    return False, _EmbeddedProviderError(error) if error else None


def _refused_wait(failure: Exception, ticket: Ticket) -> Optional[float]:
    """Seconds a refusal for the rate asked for, 0 when it named none; None for every other failure, a spent plan or
    daily allowance included. The classifier decides, without its plugins: they are asked once per failed request, by
    the caller."""
    from agent.agent_runtime_helpers import extract_api_error_context
    from agent.auxiliary_client import _ClassifiedAttempt
    from agent.auxiliary_rate_limit_backoff import rate_limit_retry_after
    from agent.credential_pool_timestamps import _parse_absolute_timestamp
    from agent.error_classifier import _error_payload, _extract_error_body, classify_api_error, names_quota_exhaustion
    from agent.retry_utils import RETRY_AFTER_CAP_S

    if isinstance(failure, _ClassifiedAttempt):
        failure = failure.failure.error
    classified = classify_api_error(failure, provider=ticket.provider, model=ticket.model, ask_plugins=False)
    if not classified.retryable or classified.reason not in _RATE_REASONS:
        return None
    context = extract_api_error_context(failure)
    wait, reset_at = rate_limit_retry_after(failure), _parse_absolute_timestamp(context.get("reset_at"))
    if wait is None and reset_at is not None and reset_at > time.time():
        wait = reset_at - time.time()
    if wait is not None:
        return wait if wait <= RETRY_AFTER_CAP_S else None
    if _error_payload(_extract_error_body(failure)).get("status") == "RESOURCE_EXHAUSTED":
        spent = classified.error_context.get("quota_exhausted")  # Google words every limit as a quota
    else:
        spent = names_quota_exhaustion(str(context.get("message") or ""))
    return None if spent else 0.0


@contextlib.contextmanager
def _settled(ticket: Ticket) -> Iterator[Ticket]:
    """Judge how ``ticket`` ended, the same way for every kind of call. Accepted means the provider answered: not a
    failure inside an HTTP 200 reply, an empty reply, or a stream that only opened."""
    from agent.auxiliary_call_outcome import is_cancellation

    failure: Optional[BaseException] = None
    accepted = False
    try:
        yield ticket
        (accepted, failure), ticket.reply = _judge(ticket.reply), None
    except BaseException as exc:
        failure = exc
        raise
    finally:
        try:
            if isinstance(failure, Exception) and ticket.open and not is_cancellation(failure):
                ticket.wait = _refused_wait(failure, ticket)
        finally:
            _release(ticket, accepted=accepted)


def _login(owner: Any) -> str:
    """Which account ``owner`` (an agent or a client) sends with, without minting a token. A token source counts as one
    account only by its stable ``cache_identity``, and within its profile (the command reads that profile's files);
    an unknown account is never taken for another one: its owner gets a login of its own."""
    from hermes_constants import get_hermes_home

    attributes = getattr(owner, "__dict__", {})
    source = attributes.get("_api_key_provider")  # where the OpenAI SDK parks a callable key
    api_key = source if callable(source) else getattr(owner, "api_key", None)
    identity = getattr(api_key, "cache_identity", None) if callable(api_key) else None
    if isinstance(identity, str) and identity:
        return f"source\0{get_hermes_home()}\0{identity}"
    if isinstance(api_key, str) and api_key:
        # Not a key: the AWS SDK signs with the profile's own account.
        return f"{get_hermes_home()}\0{api_key}" if api_key == "aws-sdk" else api_key
    return f"owner\0{attributes.setdefault('_pacing_login', next(_sequence))}"


def _lane_for(owner: Any, model: Any) -> _Lane:
    base_url = str(getattr(owner, "base_url", None) or "").rstrip("/")
    key = hashlib.sha256("\0".join((_login(owner), base_url, str(model or ""))).encode()).hexdigest()
    with _lock:
        lane = _lanes.get(key)
        if lane is None:
            if len(_lanes) >= 256:
                waited_for = {w.lane for w in _waiting}
                for old in [k for k, v in _lanes.items() if not v.in_flight and v not in waited_for]:
                    del _lanes[old]
            lane = _lanes[key] = _Lane(f"{model or 'model'} (login {key[:6]})")
        return lane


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
        pause = ticket.lane.asked_until - now if ticket.paced else 0.0
    if pause >= 1:
        notice = t("request_pacing.paused", seconds=round(pause), ahead=ahead)
    else:
        notice = t("request_pacing.waiting", ahead=ahead, waited=round(waited))
    agent._emit_diagnostic_wait(notice)


def end_waits(agent: Any) -> None:
    """The session of ``agent`` is over: a request of it that still waits for its turn is never sent."""
    with contextlib.suppress(AttributeError):  # no agent was built yet: nothing of it waits
        agent._session_ended = True


def _stop_if_over(agent: Any) -> None:
    """Raise when the turn a waiting request belongs to was stopped, redirected or closed, or the process is exiting."""
    from agent.turn_interrupt_exit import is_interrupt_requested

    if (agent is not None and (is_interrupt_requested(agent) or getattr(agent, "_session_ended", False) is True)
            or not threading.main_thread().is_alive()):
        raise InterruptedError("Interrupted while waiting for the provider's rate limit")


def _wait_turn(agent: Any, ticket: Ticket) -> None:
    began, announced = time.monotonic(), 0.0
    while (pause := _poll(ticket)) > 0:
        _stop_if_over(agent)
        waited = time.monotonic() - began
        if waited >= 1.0 and (not announced or waited - announced >= _NOTICE_EVERY_S):
            announced = waited
            _announce(agent, ticket, waited)
        ticket.granted.wait(pause)
    _stop_if_over(agent)
    # A long wait can outlive a short-lived key, as in the retry backoff.
    agent._adopt_nous_key_before_expiry()
    ticket.waited = time.monotonic() - began


@contextlib.contextmanager
def request_turn(agent: Any, retry: Any) -> Iterator[Ticket]:
    """One agent request's turn: wait for it when its lane is limited; the caller leaves the provider's answer in
    ``reply``. Raises ``InterruptedError`` when the turn ends or is redirected while waiting."""
    order = getattr(retry, "pacing_order", None)
    retry.pacing_order = order = next(_sequence) if order is None else order
    lane = _lane_for(agent, agent.model)
    ticket = retry.pacing_ticket = Ticket(lane, id(agent), _priority(agent), order, agent.provider, agent.model,
                                          paced=not lane.last_refusal or not _can_move(agent))
    token = _turn_agent.set(agent)
    try:
        with _settled(ticket):
            if not _enqueue(ticket):
                _wait_turn(agent, ticket)
            yield ticket
    finally:
        _turn_agent.reset(token)


def may_requeue(agent: Any, retry: Any, classified: Any) -> bool:
    """Whether the call just refused for the rate should simply queue again without spending one of its attempts:
    other agents on the lane are being served or are waiting with it, and the provider has not kept this one waiting
    longer than it said. The user's chat retries on its own timing when the provider named no pause."""
    ticket, retry.pacing_ticket = retry.pacing_ticket, None
    if ticket is None or ticket.wait is None or _can_move(agent) or not classified.retryable or (
            classified.reason not in _RATE_REASONS):
        return False
    now = time.monotonic()
    with _lock:
        lane = ticket.lane
        served = lane.last_served is not None and lane.last_served.owner != ticket.owner and (
            lane.last_served.started > ticket.started - RECENT_S)
        peers = any(w.lane is lane and w.owner != ticket.owner and w.priority != AUXILIARY
                    for w in itertools.chain(lane.in_flight, _waiting))
        retry.pacing_asked_s = max(retry.pacing_asked_s, ticket.wait)
        since = retry.pacing_spared_since or now
        spare = ((ticket.wait > 0 or ticket.priority == BACKGROUND) and (served or peers) and lane.holding(now)
                 and max(now, lane.open_at) - since <= retry.pacing_asked_s + SPARE_MARGIN_S)
        if spare:
            retry.pacing_spared_since = since
        return spare


def _auxiliary_ticket(owner: Any, model: Any, provider: Any) -> Ticket:
    return Ticket(_lane_for(owner, model), 0, AUXILIARY, next(_sequence), str(provider or ""), str(model or ""))


def _auxiliary_pauses(ticket: Ticket) -> Iterator[float]:
    """The sleeps before an auxiliary call may go: a short wait for the lane, then it goes unpaced. Raises when the
    call is cancelled meanwhile."""
    from agent.auxiliary_client import AuxiliaryExplicitCancellation, _aux_interrupt_cancel_requested, _aux_interrupt_protected
    from tools.context import is_interrupted

    if _enqueue(ticket):
        return
    began, agent = time.monotonic(), _turn_agent.get()
    while True:
        if _aux_interrupt_cancel_requested():
            raise AuxiliaryExplicitCancellation()
        if is_interrupted() and not _aux_interrupt_protected():
            raise InterruptedError("Interrupted while waiting for the provider's rate limit")
        _stop_if_over(agent)
        now = time.monotonic()
        with _lock:
            if ticket.paced and (now - began >= AUXILIARY_WAIT_S or ticket.lane.asked_until - now > AUXILIARY_WAIT_S):
                ticket.paced = False
                _pump(now)
        if not (pause := _poll(ticket)):
            return
        yield pause


@contextlib.contextmanager
def auxiliary_turn(owner: Any, model: Any, provider: Any) -> Iterator[Ticket]:
    """:func:`request_turn` for an auxiliary call (title, summary, vision)."""
    with _settled(_auxiliary_ticket(owner, model, provider)) as ticket:
        for pause in _auxiliary_pauses(ticket):
            ticket.granted.wait(pause)
        yield ticket


def auxiliary(call: Any) -> Any:
    """Decorate ``call(client, kwargs, **options)`` so each auxiliary request takes its turn."""
    if inspect.iscoroutinefunction(call):
        @functools.wraps(call)
        async def paced_async(client: Any, kwargs: dict[str, Any], **options: Any) -> Any:
            with _settled(_auxiliary_ticket(client, kwargs.get("model"), options.get("provider"))) as ticket:
                for pause in _auxiliary_pauses(ticket):
                    await asyncio.sleep(pause)
                reply = ticket.reply = await call(client, kwargs, **options)
            return reply
        return paced_async

    @functools.wraps(call)
    def paced(client: Any, kwargs: dict[str, Any], **options: Any) -> Any:
        with auxiliary_turn(client, kwargs.get("model"), options.get("provider")) as ticket:
            reply = ticket.reply = call(client, kwargs, **options)
        return reply
    return paced


def reset_for_tests() -> None:
    with _lock:
        _lanes.clear()
        _waiting.clear()
