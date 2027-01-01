"""No-progress watchdog for streamed chat-completions auxiliary calls (#100501).

The consumer blocks inside the SDK's chunk iterator, so a silent stream is only noticed when the
httpx read timeout (the full auxiliary request budget, >= 300s for compression) expires; the host
compression wait gives up first and the attempt dies with no fallback. The window is enforced from a
Timer that only ``shutdown()``s this attempt's socket: that is FD-safe from a stranger thread
(#70773), wakes the owner's blocked read, and the owner still closes the stream in its ``finally``
so the pool drops the dead connection instead of recycling it.
"""

from __future__ import annotations

import inspect
import threading
import time
from types import SimpleNamespace
from typing import Any, Optional

from agent.sleep_clock import awake_seconds


def _stream_socket(stream: Any) -> Any:
    """The raw socket under an SDK chunk stream (``stream.response`` is the ``httpx.Response``)."""
    from agent.agent_runtime_helpers import _socket_from_response
    response = getattr(stream, "response", None)
    return _socket_from_response(response) if response is not None else None


def _close_chunk_stream(chunks: Any, *, allow_aclose: bool = False) -> Any:
    """Best-effort ``close()`` (or ``aclose()``); returns a pending awaitable or None."""
    close_fn = getattr(chunks, "close", None) or (
        getattr(chunks, "aclose", None) if allow_aclose else None)
    if not callable(close_fn):
        return None
    try:
        result = close_fn()
    except Exception:
        return None
    return result if inspect.isawaitable(result) else None


class ChatStreamWatchdog:
    """Re-armed by substantive chunks only. Silence before the first token is bounded by
    *first_token_window* (the main loop's stale patience: reasoning models think silently for
    minutes); ``None`` leaves it to the request timeout (a local server's silent prefill).
    Windows run on the awake clock, so time the computer spends asleep doesn't count. *host_deadline*
    (absolute ``time.monotonic()``, or a callable returning it) also severs a stream that keeps
    trickling tokens or went silent once the waiting host stopped waiting (#173219)."""

    def __init__(self, stream: Any, window: float, *, first_token_window: Optional[float] = None,
                 host_deadline: Any = None):
        self.window = window
        self._host_deadline = host_deadline
        self.first_token_window = first_token_window
        self._started = awake_seconds()
        self._lock = threading.Lock()
        self._deadline: Optional[float] = None
        self._timer: Optional[threading.Timer] = None
        self._generation = 0
        self._done = False
        self.saw_progress = False
        self.fired = False
        self.host_deadline_fired = False
        # Pin THIS attempt's socket now and retire the watchdog before the response hands its
        # connection back to the pool: a timer callback that already woke must never shut down a
        # pooled connection a later request has acquired (keepalive reuse).
        self._sock = _stream_socket(stream)
        self._fence_release(getattr(getattr(stream, "response", None), "stream", None))
        if first_token_window is not None:
            self._rearm(first_token_window)
        else:
            self._schedule()  # only the host deadline (if any) bounds the first token

    def _fence_release(self, body: Any) -> None:
        release = getattr(body, "close", None)
        if self._sock is None or not callable(release):
            return

        def fenced_release() -> None:
            with self._lock:
                self._done = True
            release()

        try:
            body.close = fenced_release
        except (AttributeError, TypeError):
            self._sock = None  # cannot fence the release: never shut down a socket we may not own

    def _rearm(self, window: float) -> None:
        # A pending timer re-checks the deadline when it fires; replace it only when the new
        # deadline is earlier (the first token swaps the long first-token window for the short one, or
        # arms the first window under a host-deadline-only timer).
        previous, self._deadline = self._deadline, awake_seconds() + window
        if self._timer is None or previous is None or self._deadline < previous:
            if self._timer is not None:
                self._timer.cancel()
            self._schedule()

    def _host_due_in(self) -> Optional[float]:
        host = self._host_deadline() if callable(self._host_deadline) else self._host_deadline
        return host - time.monotonic() if isinstance(host, (int, float)) else None

    def _due_in(self) -> Optional[float]:
        """Seconds until the earlier of the no-progress deadline and the host deadline (None: neither)."""
        dues = [d for d in (None if self._deadline is None else self._deadline - awake_seconds(),
                            self._host_due_in()) if d is not None]
        return min(dues) if dues else None

    def _schedule(self) -> None:
        delay = self._due_in()
        if delay is None:
            return
        self._generation += 1
        self._timer = threading.Timer(max(delay, 0.0), self._fire, args=(self._generation,))
        self._timer.daemon = True
        self._timer.start()

    def progress(self) -> None:
        with self._lock:
            self.saw_progress = True
            if not self._done:
                self._rearm(self.window)

    def _fire(self, generation: int) -> None:
        # Decision and shutdown happen under the lock the fenced release takes, so a retired
        # attempt (or a timer superseded by ``_rearm`` after it already woke) never acts.
        with self._lock:
            if self._done or generation != self._generation:
                return
            remaining = self._due_in()
            if remaining is None:
                return
            if remaining > 0:
                self._schedule()
                return
            self.fired = True
            self.host_deadline_fired = (host := self._host_due_in()) is not None and host <= 0
            if self._sock is not None:
                from agent.agent_runtime_helpers import _shutdown_socket
                _shutdown_socket(self._sock)

    def finish(self) -> None:
        with self._lock:
            self._done = True
            timer = self._timer
        if timer is not None:
            timer.cancel()

    def timeout_error(self) -> TimeoutError:
        """Zero-output stalls say "no-progress timeout" (same-provider retry stays allowed, see
        ``_should_skip_same_provider_retry``); a mid-stream stall goes straight to fallback."""
        elapsed = awake_seconds() - self._started
        if self.host_deadline_fired:
            return TimeoutError(f"Auxiliary chat stream timed out at the host deadline ({elapsed:.1f}s elapsed)")
        if not self.saw_progress:
            return TimeoutError(
                f"Auxiliary chat stream produced no output within {self.first_token_window or 0:.1f}s "
                f"(no-progress timeout, {elapsed:.1f}s elapsed)")
        return TimeoutError(
            f"Auxiliary chat stream stalled: no new output for {self.window:.1f}s "
            f"({elapsed:.1f}s elapsed, timed out)")


def chat_stream_windows(client: Any, kwargs: dict, task: Optional[str]) -> tuple[float, Optional[float]]:
    """(inter-chunk window, first-token window) for a streamed chat-completions attempt. Between
    chunks: the Codex guard's window (``auxiliary.<task>.no_progress_timeout``, 60s default). Before
    the first token: the main loop's cloud stale patience for the routed provider (its explicit
    ``providers.<id>.stale_timeout_seconds``, else context-scaled with the reasoning-model floor), so
    a model thinking silently on a large prompt is not cut; local servers keep their silent prefill
    on the request timeout (None). Both are capped at the request timeout."""
    from agent.auxiliary_client import (
        _AUX_STREAM_NO_PROGRESS_TIMEOUT_SECONDS, _RELAY_AUX_CALL_CONTEXT, _get_task_no_progress_timeout)
    from agent.chat_completion_helpers import _cloud_stale_timeout_for
    from agent.process_transport import waits_like_local
    window = _get_task_no_progress_timeout(task or "") or _AUX_STREAM_NO_PROGRESS_TIMEOUT_SECONDS
    first = None
    provider = (_RELAY_AUX_CALL_CONTEXT.get() or {}).get("stream_provider") or ""
    if not waits_like_local(getattr(client, "base_url", ""), provider):
        route = SimpleNamespace(provider=provider, model=kwargs.get("model"))
        first = max(window, _cloud_stale_timeout_for(route, kwargs))
    timeout = kwargs.get("timeout")
    if isinstance(timeout, (int, float)) and timeout > 0:
        window = min(window, float(timeout))
        first = min(first, float(timeout)) if first is not None else None
    return window, first


def consume_chat_stream(chunks: Any, acc: Any, no_progress: Optional[tuple[float, Optional[float]]]) -> None:
    """Feed *chunks* into the accumulator *acc*. Under a ``(window, first_token_window)`` watchdog a
    silent stream raises TimeoutError, except after the terminal chunk: with finish_reason (and any
    usage) in hand a stall is teardown, so the completed response and its billed usage are kept."""
    if not no_progress:
        for chunk in chunks:
            acc.feed(chunk)
        return
    # Read on the owner thread: the deadline is thread-local and the watchdog fires from a Timer thread.
    from agent.auxiliary_client import _aux_stream_deadline
    watchdog = ChatStreamWatchdog(chunks, no_progress[0], first_token_window=no_progress[1],
                                  host_deadline=getattr(_aux_stream_deadline, "value", None))
    try:
        for chunk in chunks:
            if acc.feed(chunk):
                watchdog.progress()
    except Exception:
        if not watchdog.fired:
            raise
    finally:
        watchdog.finish()
    if watchdog.fired and not acc.finish_reason:  # outside the handler: no context, the deadline is the verdict
        raise watchdog.timeout_error()
