"""How long agent and gateway start wait for the machine installer lock, and :func:`installs_held` for
read-only diagnostics that must not install.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Optional


# An agent start waits this long for another installer (the detached default-plugin child) to finish.
_STARTUP_LOCK_WAIT = 300.0
# A gateway start waits at most this long IN ALL (every row, every home) for another installer: past it,
# the gateway serves the platforms that are ready, and a plugin that installer still fetches arrives once
# it lands (where the running gateway applies it) or at the next start. Never minutes of nothing served.
_GATEWAY_START_LOCK_WAIT = 30.0
_lock_deadline: ContextVar[Optional[float]] = ContextVar("left_core_lock_deadline", default=None)
_installs_held: ContextVar[bool] = ContextVar("left_core_installs_held", default=False)


@contextmanager
def installs_held():
    """No migration attempt inside (a read-only diagnostic such as ``hermes doctor``, whose provider checks run
    the runtime resolver): the unknown-provider and host hints still name the install command."""
    token = _installs_held.set(True)
    try:
        yield
    finally:
        _installs_held.reset(token)


@contextmanager
def gateway_start_lock_budget():
    """One :data:`_GATEWAY_START_LOCK_WAIT` for every installer-lock wait inside (a gateway start's homes and
    rows share it, so two homes or two rows never add up to minutes)."""
    import time
    token = _lock_deadline.set(time.monotonic() + _GATEWAY_START_LOCK_WAIT)
    try:
        yield
    finally:
        _lock_deadline.reset(token)


def startup_lock_wait(*, gateway_start: bool) -> float:
    """Seconds a start may still wait for another installer's lock: an agent start the long wait, a gateway
    start what is left of its :func:`gateway_start_lock_budget` (or one :data:`_GATEWAY_START_LOCK_WAIT`)."""
    import time
    if not gateway_start:
        return _STARTUP_LOCK_WAIT
    deadline = _lock_deadline.get()
    return _GATEWAY_START_LOCK_WAIT if deadline is None else max(0.0, deadline - time.monotonic())
