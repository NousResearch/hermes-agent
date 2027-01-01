"""Durable, read-only evidence of a turn waiting for its network route.

The gateway drain binds :data:`admission_wait` around one claimed admission's turn (see
``gateway/session_ingress.py``); ``wait_for_network`` reports entering and leaving its wait through it.
The record is stored beside the admission row, keyed by its admission id (``AdmissionRepository.record_wait``),
under the claim's exact owner epoch and generation, so a stale worker cannot write it and a reclaimed row never
reads it. It grants nothing: no resume, no replay, no boot requeue.

Pooled workers (``agent/daemon_pool.py``, subagent executors included) copy this variable into their
threads, so a binding only answers for the agent it was bound for (:meth:`WaitBinding.owns`). Every failure here is logged and swallowed: evidence must never change
the turn's own behaviour. An expected refusal (a newer owner or claim fenced this one out) logs at DEBUG;
anything else logs at WARNING, since a failed clear leaves a record showing in ``/status``.
"""

from __future__ import annotations

import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable

from persistence.core.errors import FenceStale

logger = logging.getLogger(__name__)

__all__ = ["WaitBinding", "admission_wait", "wait_cleared", "wait_started"]


@dataclass(frozen=True, slots=True)
class WaitBinding:
    """One claimed admission's wait sink: ``owns(agent)`` decides attribution; ``record(first, deadline)``
    and ``clear()`` write under the claim's fence."""

    owns: Callable[[Any], bool]
    record: Callable[[float, float], Any]
    clear: Callable[[], Any]


admission_wait: ContextVar[WaitBinding | None] = ContextVar("admission_wait", default=None)


def _swallowed(what: str, exc: Exception) -> None:
    """A fence refusal logs at DEBUG, anything else at WARNING."""
    level = logging.DEBUG if isinstance(exc, FenceStale) else logging.WARNING
    logger.log(level, "wait evidence: %s", what, exc_info=exc)


def _binding_for(agent: Any) -> WaitBinding | None:
    binding = admission_wait.get()
    if binding is None:
        return None
    try:
        return binding if binding.owns(agent) else None
    except Exception as exc:  # health: allow BLE001 -- evidence never changes the turn
        _swallowed("ownership check failed; recording nothing", exc)
        return None


def wait_started(agent: Any, *, remaining_s: float) -> WaitBinding | None:
    """Return the exact claim binding that recorded this wait, for cleanup on exit."""
    binding = _binding_for(agent)
    if binding is None:
        return None
    now = time.time()
    try:
        binding.record(now, now + max(float(remaining_s), 0.0))
        return binding
    except Exception as exc:  # health: allow BLE001 -- evidence never changes the turn
        _swallowed("record refused or failed", exc)
        return None


def wait_cleared(binding: WaitBinding) -> None:
    try:
        binding.clear()
    except Exception as exc:  # health: allow BLE001 -- evidence never changes the turn
        _swallowed("clear failed", exc)
