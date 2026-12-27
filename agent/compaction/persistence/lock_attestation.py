"""Compression lock holders in this process that are proven safe for a concurrent append.

A turn may start while another attempt still holds the session's compression lock only when the
attempt cannot lose that turn's rows. An in-place attempt with a captured lease watermark is the one
such case: its commit archives up to the watermark and keeps every later row live. A rotating
attempt falls back to a pre-flush tail ceiling only for older owners, so it is not attested for
zero-wait credit. An attempt whose watermark capture failed
archives everything. A holder from another process cannot be identified at all. Each attempt attests
here itself, after it captures the watermark for its own fixed mode, and withdraws when it releases
the lock. Configuration is never read.

An attestation also lapses at the attempt's initial lease expiry, read before the lock claim, so it
never outlives the row's first ``expires_at``: past that instant a successor may reclaim the row by
TTL while this attempt has not released (a failed refresher never withdraws). Refreshes never extend
it. The wall clock is the one lock expiry is compared against; the monotonic bound also ends it when
the wall clock is stepped back.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import NamedTuple


@dataclass(frozen=True)
class DeferredSession:
    """The snapshot stays detached for queue routing, but only a live holder can block a send."""

    session_id: str
    holder: str
    active: Callable[[], bool]


# A process started before ``hermes update`` already loaded an old module path; reuse its process-wide
# state so code loaded afterward reads the same deferred session and attestations.
_prior_attestation = (sys.modules.get("agent.compaction.compression_lock_attestation")
                      or sys.modules.get("agent.compression_lock_attestation"))
_prior_deferred = _prior_attestation.__dict__.get("deferred_session") if _prior_attestation is not None else None
deferred_session: ContextVar[DeferredSession | None] = (
    _prior_deferred if isinstance(_prior_deferred, ContextVar) else ContextVar("deferred_session", default=None)
)


class LeaseBound(NamedTuple):
    """The instant an attestation lapses, on both clocks."""

    wall: float
    monotonic: float


_prior_fenced = _prior_attestation.__dict__.get("_IN_PLACE_FENCED") if _prior_attestation is not None else None
_IN_PLACE_FENCED: dict[str, LeaseBound] = _prior_fenced if isinstance(_prior_fenced, dict) else {}


def lease_bound(ttl_seconds: float) -> LeaseBound:
    """Read before the lock claim: no later than the claimed row's first expiry."""
    return LeaseBound(time.time() + ttl_seconds, time.monotonic() + ttl_seconds)


def attest_in_place_fenced(holder: str, bound: LeaseBound) -> None:
    """``holder`` is a watermark-fenced in-place attempt until :func:`withdraw` or ``bound``."""
    _IN_PLACE_FENCED[holder] = bound


def withdraw(holder: str) -> None:
    _IN_PLACE_FENCED.pop(holder, None)


def is_in_place_fenced(holder: object) -> bool:
    """True only for a live, unlapsed attestation of this exact holder string."""
    bound = _IN_PLACE_FENCED.get(holder) if isinstance(holder, str) else None
    return bound is not None and time.time() < bound.wall and time.monotonic() < bound.monotonic
