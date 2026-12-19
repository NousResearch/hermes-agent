"""Bounded exit once the gateway lifecycle has finished (#165416, #108729).

The entry points hard-exit after ``asyncio.run(start_gateway(...))`` returns, but ``asyncio.run``
itself can keep the loop alive after teardown: it cancels leftover tasks and joins the default
executor, where a platform SDK read blocked on a dead socket never finishes. The process then keeps
the host lock and the PID file, every supervised start is refused, and a SIGTERM only reaches the
gateway's stop handler, which has nothing left to stop. ``exit_after_teardown`` wraps the lifecycle
coroutine: once it ends, the exit is forced after a short grace, or at once on SIGTERM/SIGINT.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
import logging
import os
import signal
import threading
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger(__name__)

# asyncio.run's own cleanup (task cancellation, executor join) normally takes milliseconds.
POST_TEARDOWN_EXIT_GRACE_S = 10.0
# Bound on best-effort warning log + graceful cleanup before invoking os._exit directly (#165416).
POST_TEARDOWN_CLEANUP_TIMEOUT_S = 2.0


def _graceful_exit(code: int) -> None:
    from gateway.run import _exit_after_graceful_shutdown
    _exit_after_graceful_shutdown(code)


def _warn_lingering(grace: float, code: int) -> None:
    with suppress(Exception):
        lingering = sorted(t.name for t in threading.enumerate()
                           if not t.daemon and t is not threading.main_thread())
        logger.warning("Gateway teardown finished %.0fs ago but the process has not exited "
                       "(non-daemon threads: %s) — forcing exit %s", grace, lingering or "none", code)


def arm_post_teardown_exit(code: int, *, grace_s: Optional[float] = None,
                           hard_exit: Optional[Callable[[int], None]] = None,
                           cleanup_timeout_s: Optional[float] = None,
                           force_exit: Optional[Callable[[int], None]] = None) -> threading.Event:
    """Exit with ``code`` after ``grace_s`` unless ``asyncio.run`` has returned by then (it closes the
    loop, and the entry point exits on its own); set the returned event, or send SIGTERM/SIGINT while
    the loop still runs, to exit now."""
    now = threading.Event()
    grace = POST_TEARDOWN_EXIT_GRACE_S if grace_s is None else grace_s
    cleanup_timeout = POST_TEARDOWN_CLEANUP_TIMEOUT_S if cleanup_timeout_s is None else cleanup_timeout_s
    fallback_exit = os._exit if force_exit is None else force_exit
    try:
        loop: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    def _fire() -> None:
        signalled = now.wait(grace)
        if loop is not None and loop.is_closed():
            return
        if hard_exit is not None:
            if not signalled:
                _warn_lingering(grace, code)
            hard_exit(code)
            return

        def _cleanup_and_exit() -> None:
            if not signalled:
                _warn_lingering(grace, code)
            _graceful_exit(code)

        try:
            # health: allow HX012 -- bounded cleanup helper before direct os._exit backstop; no profile I/O
            helper = threading.Thread(target=_cleanup_and_exit, daemon=True, name="gateway-post-teardown-cleanup")
            helper.start()
        except (RuntimeError, OSError):
            fallback_exit(code)
            return
        helper.join(timeout=cleanup_timeout)
        if helper.is_alive():
            fallback_exit(code)

    # health: allow HX012 -- process-wide hard-exit backstop intentionally independent of caller profile context
    threading.Thread(target=_fire, daemon=True, name="gateway-post-teardown-exit").start()
    for sig in (signal.SIGTERM, signal.SIGINT):
        if loop is None:
            break
        try:
            loop.add_signal_handler(sig, now.set)  # windows-footgun: ok — NotImplementedError caught below
        except (NotImplementedError, RuntimeError, ValueError):
            pass  # Windows, or off the main thread: the timer still bounds the exit there
    return now


async def exit_after_teardown(start: Callable[..., Awaitable[bool]], *args: Any, grace_s: Optional[float] = None,
                              hard_exit: Optional[Callable[[int], None]] = None, **kwargs: Any) -> bool:
    """Await ``start(*args, **kwargs)`` (``start_gateway``); when it ends, arm the bounded exit with
    the code it chose. Called lazily so a wrapper that never runs leaves no unawaited coroutine."""
    code = 1
    try:
        result = await start(*args, **kwargs)
        code = 0 if result else 1
        return result
    except SystemExit as exc:
        code = 0 if exc.code is None else exc.code if isinstance(exc.code, int) else 1
        raise
    except KeyboardInterrupt:
        code = 0
        raise
    finally:
        arm_post_teardown_exit(code, grace_s=grace_s, hard_exit=hard_exit)
