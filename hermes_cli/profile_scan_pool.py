"""Process-pool for the per-profile session-store reads (card 8909).

Threading is GIL-capped: the same fan-out handler costs 0.18-0.26 s per call across
6 PROCESSES but 2.13 s across 8 threads, and cpu/wall pins at ~2.5 cores at ANY
thread count (wiki gateway-session-list-gil-bound-2026-12-11; control harness
``probes/profiles_sessions_scale.py``). The 8919 cache absorbs the repeat polls —
this module is what makes the MISS path scale: the per-profile store reads run on
worker processes and the parent merges serialized results.

The pool NEVER shares sqlite handles: workers start via the ``spawn`` context
(nothing is inherited, ever) and every request opens its own read connection on the
worker and closes it before returning. The worker entry late-imports the router
module so the read code has ONE source of truth (``profiles._slice_read_uncached``);
only plain picklable values cross the boundary.

The pool must never turn a readable store into an error. Kill switch, executor
construction failure, a broken pool, a per-entry timeout and a submit failure all
degrade to ``None`` outcomes — the caller's synchronous path re-reads exactly those
profiles as today. A broken executor is dropped and rebuilt for the NEXT call.
"""
from __future__ import annotations

import logging
import multiprocessing
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

from tui_gateway._env import env_float, env_int

_log = logging.getLogger(__name__)

# Knobs parsed at import like every gateway knob; tests patch the module attrs and
# readers consult them at CALL time, never capture them at definition time.
#   HERMES_PROFILE_SCAN_PROCESSES=0   kill switch: today's synchronous reads, byte-for-byte
#   HERMES_PROFILE_SCAN_POOL_SIZE=n   worker cap (default: min(16, cores)). Sized to
#                                     the PROCESS MODEL: the natural concurrency of a
#                                     fan-out is one worker per profile store (the
#                                     fleet is ~15; more workers than stores only
#                                     queue), and the sweep on this 28-core box showed
#                                     the worst-case cold burst 10.9 s -> 2.2 s (8
#                                     workers) -> 0.7 s (15 workers, cpu/wall 10.6).
#                                     The cap keeps small boxes from a swarm.
#   HERMES_PROFILE_SCAN_TIMEOUT_S=s   per-scan collection deadline (reads are tens of ms;
#                                     this only bounds a pathological box, never a healthy one)
_KILL_SWITCH = env_int("HERMES_PROFILE_SCAN_PROCESSES", 1) != 0
_DEFAULT_POOL_SIZE = max(1, min(16, os.cpu_count() or 1))
_POOL_SIZE = max(1, min(32, env_int("HERMES_PROFILE_SCAN_POOL_SIZE", _DEFAULT_POOL_SIZE)))
_TIMEOUT_S = env_float("HERMES_PROFILE_SCAN_TIMEOUT_S", 30.0)

_lock = threading.Lock()
_executor: ProcessPoolExecutor | None = None


def enabled() -> bool:
    """Is the process pool on? Consulted per call (the test/operator seam is the
    module attribute, mirroring ``session_list_cache._CACHE_TTL_SECONDS``)."""
    return _KILL_SWITCH


def _make_executor() -> ProcessPoolExecutor:
    # NEVER fork: a forked worker would inherit the parent's open sqlite fds and
    # locks (card rule). ``spawn`` starts a clean interpreter that imports fresh
    # and opens its own read connections per request.
    return ProcessPoolExecutor(max_workers=_POOL_SIZE,
                               mp_context=multiprocessing.get_context("spawn"))


def _get_executor():
    global _executor
    if not enabled():
        return None
    with _lock:
        if _executor is None:
            try:
                _executor = _make_executor()
            except Exception:  # health: allow BLE001 -- missing/degraded process support must degrade to sync reads, never fail a request
                _log.warning("profile scan pool unavailable; reading synchronously", exc_info=True)
                return None
    return _executor


def _discard_executor() -> None:
    """Drop the singleton so the NEXT call rebuilds; never wait on dying workers."""
    global _executor
    with _lock:
        ex, _executor = _executor, None
    if ex is not None:
        try:
            ex.shutdown(wait=False, cancel_futures=True)
        except Exception as exc:  # health: allow BLE001 -- the executor is already dropped; refusing shutdown only matters for the audit trail, so log, never raise
            _log.debug("dropped profile scan pool refused shutdown: %s", exc)


def _worker_entry(request: dict) -> dict:
    """ONE profile's slice read on this worker, as a plain status dict.

    Late-imports the router module so both paths execute the same read code
    (``_slice_read_uncached``); the module-level import would make the router import
    the pool first and cycle. Nothing here caches: the parent's slice cache is the
    only cache, so no worker ever holds slice state the parent cannot invalidate.
    """
    try:
        from pathlib import Path

        from hermes_cli.web_routers import profiles as profiles_routes
        return profiles_routes._slice_read_uncached(
            request["profile_name"], Path(request["home"]),
            scoped=request["scoped"], count_query=request["count_query"],
            per_profile=request["per_profile"], order=request["order"],
            full=request["full"])
    except Exception as exc:  # health: allow BLE001 -- worker boundary: a crash is an error status, which the parent maps like any failed read
        return {"status": "error", "error": str(exc)}


def scan_slices(requests: list[dict]) -> list:
    """One outcome per request — the worker's status dict, or ``None`` meaning
    "read this profile the synchronous way".

    Dispatch is BATCHED: every submit happens before the first ``result()`` is
    awaited, so one cold fan-out is parallel inside itself (the N=16 sweep collapses
    to a single scan via the response cache — a serial dispatch would still pay
    15x latency). A running pool task cannot be cancelled; a timed-out entry is
    simply not waited on and re-read synchronously (a second concurrent read of the
    same store is harmless — both are read-only).
    """
    if not requests:
        return []
    ex = _get_executor()
    if ex is None:
        return [None] * len(requests)
    try:
        futures = [ex.submit(_worker_entry, request) for request in requests]
    except Exception:  # health: allow BLE001 -- submit-side failures (pickling, dying queue) are indistinguishable from a broken pool: fall back wholesale
        _discard_executor()
        return [None] * len(requests)
    deadline = time.monotonic() + _TIMEOUT_S
    outcomes: list = []
    for index, future in enumerate(futures):
        try:
            outcomes.append(future.result(timeout=max(0.0, deadline - time.monotonic())))
        except TimeoutError:
            outcomes.append(None)
        except BrokenProcessPool:
            _discard_executor()
            outcomes.extend([None] * (len(futures) - index))
            break
        except Exception:  # health: allow BLE001 -- one unreadable outcome must not sink the response: re-read that profile synchronously
            outcomes.append(None)
    return outcomes
