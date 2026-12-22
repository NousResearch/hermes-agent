"""Best-effort accessors for the single-writer stream fence.

The fence lives on ``AIAgent`` (``_claim_stream_writer`` / ``_stream_writer_is_current``) but is
used from other streaming modules. Calling it directly would turn an *additive* safety net into a
fatal AttributeError on a partially-updated checkout, hot-reloaded gateway, duck-typed agent, or
test double (a cron job died this way). The fence may only drop a *provably* superseded stream,
never the sole writer, so when it is unavailable or raises the degradation is "no fence".
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any, TypedDict

logger = logging.getLogger(__name__)


REFUSED_WRITER_TOKEN = -1  # never equals a live token, and truthy: a refused claimer is fenced, not unfenced


def claim_stream_writer(agent: Any, admit: Any = None) -> int:
    """Claim the delta sink for this stream attempt; ``0`` (never fenced) when the agent lacks the fence or the claim raised.

    ``admit`` is the attempt's OWN liveness check (captured at open, never "whatever is active now"). A
    refused claim (a cancelled/retired attempt whose open landed late) gets ``REFUSED_WRITER_TOKEN``:
    it neither displaces the live writer nor resets its hold, and cannot write itself. ``admit`` fails
    closed: raising counts as refused, never as the unfenced ``0``."""
    if admit is None:
        return _fence_call(agent, "_claim_stream_writer", int, 0, "claim failed; proceeding unfenced")
    gate = _fail_closed(admit)
    # Declared contract: the agent's ``_claim_stream_writer_admitted`` checks ``admit`` atomically with the bump.
    if callable(getattr(agent, ADMITTED_CLAIM, None)):
        return _fence_call(agent, ADMITTED_CLAIM, int, 0, "claim failed; proceeding unfenced", gate)
    # A legacy claimer (or no fence at all): check first, then the old zero-argument call (not atomic).
    if not gate():
        return REFUSED_WRITER_TOKEN
    return _fence_call(agent, "_claim_stream_writer", int, 0, "claim failed; proceeding unfenced")


ADMITTED_CLAIM = "_claim_stream_writer_admitted"


def _fail_closed(admit: Any):
    def gate() -> bool:
        try:
            return bool(admit())
        except Exception:
            logger.debug("stream single-writer: admit check failed; refusing the claim", exc_info=True)
            return False
    return gate


class AttemptState(TypedDict):
    """``_StreamingCall.stream_attempt_state``: the open attempt id, cancelled ids and discard counters."""
    current: int
    cancelled: set[int]
    discarded_chunks: int
    discarded_bytes: int
    writer_tokens: dict[int, int]


def attempt_active_locked(state: AttemptState, attempt_id: int) -> bool:
    """Caller holds ``stream_attempt_lock``: ``attempt_id`` is the open attempt and was not cancelled. The one
    home for this check: accounting uses it as is; display admission adds the request-local cancel on top."""
    return attempt_id == int(state["current"]) and attempt_id not in state["cancelled"]


# Attempt-scoped admission for a ``_StreamingCall``-shaped request (``agent``, ``stream_attempt_lock``,
# ``stream_attempt_state``, ``_request_cancelled``). ``attempt_id`` is the id captured when the stream
# opened; ``None`` (a legacy caller) means the attempt open now. One lock order everywhere:
# ``stream_attempt_lock`` -> ``agent._stream_writer_lock``; nothing here runs a user callback.
def _current_attempt(call: Any, attempt_id: int | None) -> int:
    return int(call.stream_attempt_state["current"]) if attempt_id is None else attempt_id


def capture_turn_generation(agent: Any) -> int:
    """Snapshot the agent's current turn-bind generation before dispatching a stream request."""
    return int(getattr(agent, "_stream_turn_generation", 0) or 0)


def _attempt_admitted_locked(call: Any, attempt_id: int | None) -> bool:
    """Caller holds ``stream_attempt_lock``: the request is live, belongs to the current turn, and THIS attempt is current."""
    expected_gen = getattr(call, "_turn_generation", None)
    if expected_gen is not None and capture_turn_generation(call.agent) != expected_gen:
        return False
    return not call._request_cancelled["value"] and attempt_active_locked(
        call.stream_attempt_state, _current_attempt(call, attempt_id))


@contextlib.contextmanager
def admit_attempt_headers(call: Any, attempt_id: int | None):
    """Hold the attempt lock while publishing header state, so a cancel cannot interleave; yields admission.
    Only attribute publication runs inside: never notice delivery, callbacks or socket aborts."""
    with call.stream_attempt_lock:
        yield _attempt_admitted_locked(call, attempt_id)


def claim_writer_for_attempt(call: Any, attempt_id: int | None) -> int:
    """Claim the delta sink only while ``attempt_id`` is admitted (atomic with the token bump)."""
    if getattr(call, "stream_attempt_lock", None) is None:
        return claim_stream_writer(call.agent)
    with call.stream_attempt_lock:
        token = claim_stream_writer(call.agent, lambda: _attempt_admitted_locked(call, attempt_id))
        resolved_id = attempt_id if attempt_id is not None else int(call.stream_attempt_state["current"])
        if token != REFUSED_WRITER_TOKEN and resolved_id > 0:
            call.stream_attempt_state.setdefault("writer_tokens", {})[int(resolved_id)] = token
        return token


def attempt_still_admitted(call: Any, attempt_id: int | None) -> bool:
    """Per-emission re-check for a replay, run after ``on_first_delta`` and before each channel: the attempt is
    still admitted AND its writer claim is still the live one, so a /stop or a newer writer landing in any earlier
    callback emits nothing more. Reads state under the attempt lock; never runs a callback inside it."""
    if getattr(call, "stream_attempt_lock", None) is not None:
        with call.stream_attempt_lock:
            if not _attempt_admitted_locked(call, attempt_id):
                return False
    return stream_writer_is_current(call.agent, call._writer_token or 0)


ADOPT_WRITER = "_adopt_stream_writer_admitted"


def claim_replay_writer(call: Any, attempt_id: int | None) -> bool:
    """A completed response (5xx recovery, completed-object adoption) never reached ``on_stream_created``:
    claim under the ORIGINAL attempt's admission before replaying. An earlier claim by this attempt is reused,
    never doubled; on a thread that does not hold it (a fresh handoff worker) it is adopted only while the
    attempt is admitted and that claim is still the live writer, never re-claimed over a newer one.
    False = refused (cancelled or superseded): replay nothing."""
    token = call._writer_token
    if token is None:
        call._writer_token = claim_writer_for_attempt(call, attempt_id)
    elif token not in (0, REFUSED_WRITER_TOKEN) and not _thread_holds(call.agent, token):
        if not _adopt_writer_for_attempt(call, attempt_id, token):
            call._writer_token = REFUSED_WRITER_TOKEN
    return call._writer_token != REFUSED_WRITER_TOKEN


def _thread_holds(agent: Any, token: int) -> bool:
    return getattr(getattr(agent, "_stream_writer_tls", None), "token", None) == token


def _adopt_writer_for_attempt(call: Any, attempt_id: int | None, token: int) -> bool:
    """Pin ``token`` on this thread without a bump (attempt lock -> writer lock). An agent without the declared
    adopt method cannot pin: it passes only while admitted and current, and every emission re-checks both."""
    if getattr(call, "stream_attempt_lock", None) is None:
        return stream_writer_is_current(call.agent, token)
    with call.stream_attempt_lock:
        gate = _fail_closed(lambda: _attempt_admitted_locked(call, attempt_id))
        if callable(getattr(call.agent, ADOPT_WRITER, None)):
            return _fence_call(call.agent, ADOPT_WRITER, bool, False, "adopt failed; refusing the replay", token, gate)
        return gate() and stream_writer_is_current(call.agent, token)


def newer_attempt_open(call: Any, attempt_id: int | None) -> bool:
    """True for a stale open callback: a newer attempt owns the response slot and the writer."""
    if attempt_id is None:
        return False
    with call.stream_attempt_lock:
        return attempt_id != int(call.stream_attempt_state["current"])


def skip_stale_open(call: Any, attempt_id: int | None, on_open: Any):
    """Wrap a stream-open callback: a stale open (a newer attempt already opened) touches nothing."""
    def opened(raw_stream: Any) -> None:
        if not newer_attempt_open(call, attempt_id):
            on_open(raw_stream)
    return opened


def supersede_stream_writer(agent: Any, expected_token: int | None) -> int | None:
    """Invalidate ``expected_token`` on cancel so in-flight delivery callbacks fence immediately (best effort).

    Returns the post-supersede writer token when ``expected_token`` matched (so a terminal
    stub warning can still present if no replacement writer claims), else ``None``.
    """
    if expected_token and expected_token != REFUSED_WRITER_TOKEN:
        return _fence_call(
            agent,
            "_supersede_stream_writer",
            lambda r: int(r) if isinstance(r, int) else None,
            None,
            "supersede failed",
            int(expected_token),
        )
    return None


def scrub_active_stream_delta(agent: Any, text: str) -> str:
    """Best-effort scrub through the active attempt's think/context scrubbers (fails closed to '')."""
    return _fence_call(
        agent,
        "_scrub_active_stream_delta",
        lambda r: r if isinstance(r, str) else "",
        "",
        "scrub active delta failed",
        text,
    )


def deliver_owned_warning_delta(agent: Any, text: str, expected_tokens: tuple[int | None, ...]) -> bool:
    """Best-effort owned-writer terminal warning delivery (safe on legacy/duck-typed agents)."""
    return bool(
        _fence_call(
            agent,
            "_deliver_owned_warning_delta",
            bool,
            False,
            "deliver owned warning failed",
            text,
            expected_tokens,
        )
    )


def retire_stream_writer(agent: Any) -> None:
    """Supersede every earlier stream attempt at turn bind, before the new request claims (best effort)."""
    _fence_call(agent, "_retire_stream_writer", lambda _: None, None, "retire failed; earlier attempts stay current")


def stream_writer_is_current(agent: Any, token: int) -> bool:
    """True when ``token`` is still the active writer; ``REFUSED_WRITER_TOKEN`` is always False; a falsy token or a fence-less agent cannot prove supersession, so True."""
    if token == REFUSED_WRITER_TOKEN:
        return False
    if not token:
        return True
    return _fence_call(agent, "_stream_writer_is_current", bool, True, "is_current check failed; treating as current", token)


def _fence_call(agent: Any, name: str, cast, fallback, failure_note: str, *args):
    """Call ``agent.<name>(*args)`` when it exists; ``fallback`` when missing or raising (logged at debug)."""
    fn = getattr(agent, name, None)
    if callable(fn):
        try:
            return cast(fn(*args))
        except Exception:
            logger.debug("stream single-writer: %s", failure_note, exc_info=True)
    return fallback
