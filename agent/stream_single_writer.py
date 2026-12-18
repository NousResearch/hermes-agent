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
from typing import Any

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


# Attempt-scoped admission for a ``_StreamingCall``-shaped request (``agent``, ``stream_attempt_lock``,
# ``stream_attempt_state``, ``_request_cancelled``). ``attempt_id`` is the id captured when the stream
# opened; ``None`` (a legacy caller) means the attempt open now. One lock order everywhere:
# ``stream_attempt_lock`` -> ``agent._stream_writer_lock``; nothing here runs a user callback.
def _current_attempt(call: Any, attempt_id: int | None) -> int:
    return int(call.stream_attempt_state["current"]) if attempt_id is None else attempt_id


def _attempt_admitted_locked(call: Any, attempt_id: int | None) -> bool:
    """Caller holds ``stream_attempt_lock``: the request is live and THIS attempt is still the current one."""
    state, attempt_id = call.stream_attempt_state, _current_attempt(call, attempt_id)
    return (not call._request_cancelled["value"] and attempt_id == int(state["current"])
            and attempt_id not in state["cancelled"])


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
        return claim_stream_writer(call.agent, lambda: _attempt_admitted_locked(call, attempt_id))


def attempt_still_admitted(call: Any, attempt_id: int | None) -> bool:
    """Per-emission re-check, as each streamed chunk gets: a replay paused in a callback when /stop
    landed emits nothing more. Reads state under the attempt lock; never runs a callback inside it."""
    if getattr(call, "stream_attempt_lock", None) is None:
        return True
    with call.stream_attempt_lock:
        return _attempt_admitted_locked(call, attempt_id)


def claim_replay_writer(call: Any, attempt_id: int | None) -> bool:
    """A completed response (5xx recovery, completed-object adoption) never reached ``on_stream_created``:
    claim under the ORIGINAL attempt's admission before replaying; an earlier claim by this attempt is
    kept, never doubled. False = refused (cancelled or superseded): replay nothing."""
    if call._writer_token is None:
        call._writer_token = claim_writer_for_attempt(call, attempt_id)
    return call._writer_token != REFUSED_WRITER_TOKEN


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


def retire_stream_writer(agent: Any) -> None:
    """Supersede every earlier stream attempt at turn bind, before the new request claims (best effort)."""
    _fence_call(agent, "_retire_stream_writer", lambda _: None, None, "retire failed; earlier attempts stay current")


def stream_writer_is_current(agent: Any, token: int) -> bool:
    """True when ``token`` is still the active writer; a falsy token or a fence-less agent cannot prove supersession, so True."""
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
