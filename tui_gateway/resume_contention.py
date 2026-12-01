"""Transient state.db writer contention in the ``session.resume`` paths (#162062).

A resume that hit a contended writer used to fail exactly like a transcript that
cannot be read: generic error 5000 plus "start a new session" advice, and the
client never retried — the user's queued message was lost even though the lock
clears seconds later. The three resume shapes (lazy / cold / eager) and the
deferred hydration worker share these helpers:

* :func:`is_resume_contention` — the classifier: ``StoreContention`` /
  ``WriterMutexTimeout`` (or anything wrapping one) is transient; a typed
  non-lock cause, corruption and every other failure are not.
* :func:`retry_resume_read` — the transcript read retried with backoff inside a
  bounded window. Each attempt already waited the store's own patience, so the
  window bounds the *scheduling* delay between attempts (a few seconds), not the
  attempt itself; the resume RPC holds no shared lock while it waits, so a
  retrying resume cannot stall other sessions.
* :func:`resume_error` — the response once the window is spent: the retryable
  ``storage_unavailable`` code (clients retry on it — see
  ``tests/hermes_cli/test_gateway_connection_reconnect.py``) with no "start a new
  session" advice. Real read/corruption failures keep the permanent 5000 +
  :func:`resume_failed_message`.
* :func:`read_lazy_resume` / :func:`read_eager_resume_state` — the transcript
  reads themselves, as the single retried unit per resume shape. They live here
  rather than in ``methods_session`` so the resume file — already over the
  2000-line target — does not grow.
"""

from __future__ import annotations

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from .method_ctx import bind_module

if TYPE_CHECKING:
    from collections.abc import Callable

# Transcript-read retry: three attempts total, 0.5s then 1s between attempts, and no
# new attempt once 10s have passed since the first failure. The sleeps are the only
# delay the retry itself adds: each failed attempt already waited the store's own
# patience (reads: 5s busy timeout; writes: the 20s writer patience), and the lock
# holder in the field data released just before its deadline, so a prompt retry
# usually succeeds on the second attempt.
_RESUME_READ_ATTEMPTS = 3
_RESUME_READ_DELAYS_S = (0.5, 1.0)
_RESUME_READ_BUDGET_S = 10.0


def is_resume_contention(exc: Any) -> bool:
    """True when *exc* — or anything it wraps — is transient state.db writer contention.

    ``StoreContention`` answers by type and ``WriterMutexTimeout`` by its SQLITE_BUSY
    result code (both via :func:`storage_errors.is_lock_contention`); a wrapped
    string keeps its "locked"/"busy" text. A typed non-lock cause (corruption, a
    compression lease, a turn-lease fence) is not contention even when its message
    mentions a lock.
    """
    from storage_errors import is_lock_contention

    stack: list[Any] = [exc]
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if is_lock_contention(current):
            return True
        stack.append(getattr(current, "__cause__", None))
        stack.append(getattr(current, "__context__", None))
    return False


def resume_contention_message(exc: Any) -> str:
    """Exhausted-contention copy: temporary, nothing lost, retry — never "/new"."""
    return (f"Could not reopen that session right now — the session database is temporarily busy. "
            f"Details: {exc}. Nothing is lost; try again in a moment.")


def retry_resume_read(fn: Callable[[], Any], *, attempts: int = _RESUME_READ_ATTEMPTS,
                      delays: tuple[float, ...] = _RESUME_READ_DELAYS_S,
                      budget_s: float = _RESUME_READ_BUDGET_S,
                      sleep: Callable[[float], None] = time.sleep) -> Any:
    """Call ``fn``; on lock contention retry with backoff inside a bounded window.

    Non-contention errors re-raise at once (no retry). A contention error re-raises
    once the attempts or the budget are spent, so the caller can answer with the
    retryable ``storage_unavailable`` code instead of the permanent one.
    """
    started = time.monotonic()
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:  # health: allow BLE001 -- the classifier decides; anything else re-raises
            if not is_resume_contention(exc):
                raise
            attempt += 1
            if attempt >= max(1, attempts) or time.monotonic() - started >= budget_s:
                raise
            sleep(delays[min(attempt - 1, len(delays) - 1)] if delays else 0.0)


def resume_error(rid, exc: Any) -> dict:
    """The ``session.resume`` error for a transcript-read failure (#162062).

    Contention that exhausted its retry window: the retryable ``storage_unavailable``
    code (``data.retryable``) so the client retries instead of abandoning the
    session. Anything else keeps the permanent 5000 + "start a new session".
    """
    if is_resume_contention(exc):
        return _err(rid, 5000, resume_contention_message(exc),
                    data={"code": "storage_unavailable", "cause": "locked", "retryable": True})
    return _err(rid, 5000, resume_failed_message(exc))


def read_lazy_resume(ctx) -> Any:
    """The lazy mount's retried unit: retire never-drained accept rows, then read the transcript.

    Only touches ``ctx`` attributes, so it is safe called unbound as well as bound.
    """
    ctx.persistence.sessions.retire_undrained_queue_rows(ctx.target)
    return ctx.child_history(repair=True)


def read_eager_resume_state(ctx) -> Any:
    """The eager resume's retried unit: the transcript read plus its sibling reads.

    The agent build stays outside the retry (rebuilding an agent is not a
    replayable read). Runs bound to the server globals like the other split-module
    helpers: ``_stored_session_runtime_overrides`` resolves there, as it does for
    the ``methods_session`` callers.
    """
    history, display_history, raw_history = ctx.restore()
    return (history, display_history, raw_history, ctx.display_prefix(),
            _stored_session_runtime_overrides(ctx.found))


def register(server):
    bind_module(globals(), server)
