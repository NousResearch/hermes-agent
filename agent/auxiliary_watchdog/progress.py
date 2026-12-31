"""Forward-progress plumbing for streamed auxiliary calls.

Thread-local hooks the wire consumers tick per substantive payload, the waiting host's
absolute stream deadline, and ``_AUX_STREAM_NO_PROGRESS_TIMEOUT_SECONDS`` — the shared
no-progress window default the Codex guard and the chat-stream watchdog both resolve at
their lookup sites (module-attribute access), so one seam retunes every consumer.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)


# Forward-progress hooks for streamed aux calls: a fixed host deadline kills a SLOW model
# streaming a big summary as hard as a HUNG one, so wire consumers tick the progress hook only
# for non-empty payloads and the host extends its deadline while tokens move. Thread-local:
# the call and its stream consumption run on the installing thread.
_aux_progress = threading.local()
_aux_dispatch = threading.local()
_aux_provider_response = threading.local()
# Absolute monotonic deadline (time.monotonic) of the HOST waiting for this auxiliary call, when it has
# one (#99692). A host also stops waiting at its own total ceiling, while the stream consumer bounds itself
# only by _aux_stream_total_ceiling(), which is >= the host's ceiling and starts later: without this an
# abandoned summary keeps streaming (and billing) after every total-ceiling timeout.
_aux_stream_deadline = threading.local()


def _tick_hook(local: threading.local, label: str) -> None:
    """Call the thread-local hook installed on ``local``, if any. Never raises."""
    hook = getattr(local, "hook", None)
    if hook is None:
        return
    try:
        hook()
    except Exception:
        logger.debug("aux %s hook failed", label, exc_info=True)


def _notify_aux_progress() -> None:
    """Tick the installed forward-progress hook, if any."""
    _tick_hook(_aux_progress, "progress")


def _notify_aux_dispatch() -> None:
    """Record an actual provider dispatch without claiming response progress."""
    _tick_hook(_aux_dispatch, "dispatch")


def _notify_aux_timing_response() -> None:
    """Record a content-free frame (keepalive/empty delta): counts toward
    ``time_to_first_progress_ms`` but must not reset a compression inactivity fence."""
    _tick_hook(_aux_provider_response, "provider response")


def _notify_aux_provider_response() -> None:
    """Record a provider response/chunk, then preserve the liveness signal."""
    _notify_aux_timing_response()
    _notify_aux_progress()


def _aux_progress_active() -> bool:
    return getattr(_aux_progress, "hook", None) is not None


# A dead stream fails at the no-progress window (first token AND between tokens); a live
# stream re-arms per event, bounded by _aux_stream_total_ceiling().
_AUX_STREAM_NO_PROGRESS_TIMEOUT_SECONDS = 60.0


@contextlib.contextmanager
def _aux_thread_local_hook(local: threading.local, hook):
    """Install one thread-local hook, restoring the prior on exit (non-callable = passthrough)."""
    previous = getattr(local, "hook", None)
    local.hook = hook if callable(hook) else previous
    try:
        yield
    finally:
        local.hook = previous


@contextlib.contextmanager
def aux_progress_hook(hook):
    """Install *hook* as the current thread's aux forward-progress callback (None = passthrough)."""
    with _aux_thread_local_hook(_aux_progress, hook):
        yield


def _current_aux_stream_deadline() -> Optional[float]:
    """The waiting host's absolute monotonic deadline, if one is installed (read live from a callable)."""
    value = getattr(_aux_stream_deadline, "value", None)
    return value() if callable(value) else value


def _host_deadline_passed() -> bool:
    """The waiting host stopped waiting: no retry, repair or fallback may start another billable request."""
    return (deadline := _current_aux_stream_deadline()) is not None and time.monotonic() >= deadline


@contextlib.contextmanager
def aux_stream_deadline(deadline: float | Callable[[], float | None] | None):
    """Publish the host's absolute ``time.monotonic()`` deadline to the stream consumer.

    ``None`` is a passthrough; re-entrant-safe. Host->worker return leg of the progress hook: without it a
    provider worker streams to its own ``_aux_stream_total_ceiling`` after the host stopped waiting, billing
    a summary the commit fence refuses, one fresh orphan per turn (#99692).
    """
    previous = getattr(_aux_stream_deadline, "value", None)
    _aux_stream_deadline.value = deadline if isinstance(deadline, (int, float)) or callable(deadline) else previous
    try:
        yield
    finally:
        _aux_stream_deadline.value = previous
