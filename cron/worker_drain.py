"""Attempt-scoped cron worker drain signals for external deployers (#125513).

A terminal executions.db row, ``last_status``, or the outer run's return value
are NOT proof that the attempt's worker has finished:

- ``run_job`` can terminalize an attempt via its inactivity timeout while the
  inner ``run_conversation`` future is still live — the detached worker's
  Future owns the session finalization and agent teardown
  (``cron.scheduler_detached_worker.defer_teardown_to_running_worker``).
- ``_wait_for_external_cron_worker_body`` returns on a terminal ledger row
  before the external worker process exits (zombie reaping is a background
  thread there).

An external deployer that pauses a job before replacing code or skill content
needs a durable, attempt-scoped "the worker for THIS attempt has fully
drained" signal. This module is that signal: one JSON-lines log under
``<home>/cron/worker-drains.jsonl``, appended exactly once per attempt after
that attempt's teardown completed — inline teardown in ``run_job``'s finally,
post-delivery teardown in ``run_one_job``, or the detached worker's Future
callback — and queryable by execution id or job id.

Absence of a record is meaningful: attempts from before this signal existed,
workers that died without teardown (SIGKILL, crash), and unmatched ids all
read as ``unknown`` — a deployer keeps the deploy closed when completion is
unproven.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows: no flock; best-effort without it.
    fcntl = None

_DRAIN_LOG_NAME = "worker-drains.jsonl"
# Bounded tail: append-only, atomically rewritten when it outgrows _PRUNE_BEYOND.
_PRUNE_BEYOND = 400
_PRUNE_KEEP = 200
# Attempts still holding a worker (claimed/running) — a job-id lookup must see all of them.
_TERMINAL_STATES = ("completed", "failed", "unknown", "cancelled", "missed")


def _drain_log_path(home: Optional[Path] = None) -> Path:
    if home is not None:
        # Explicit owner home (e.g. captured by the detached worker before its
        # Future callback runs — the callback may not inherit the profile env).
        return Path(home) / "cron" / _DRAIN_LOG_NAME
    # Resolved through cron.scheduler._get_hermes_home() at call time so
    # profile isolation and the test override both hold. Never call
    # get_hermes_home() directly here — that would freeze the shared default
    # root and break per-profile homes.
    from cron.scheduler import _get_hermes_home
    return _get_hermes_home() / "cron" / _DRAIN_LOG_NAME


def record_drain(execution_id: str, *, job_id: str = "", home: Optional[Path] = None) -> None:
    """Append this attempt's drain record. Best-effort: never raises into a run.

    The record is the LAST durable event of an attempt: callers invoke it only
    after the attempt's session finalization and agent teardown have completed,
    so a polling deployer can treat its presence as "worker fully drained".

    ``home`` pins the owning profile's home (optional): pass it when the call
    runs from a context that no longer resolves the owner's env (the detached
    worker's Future callback), so the record lands in the owner's log.
    """
    if not execution_id:
        return
    try:
        path = _drain_log_path(home)
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "execution_id": str(execution_id),
            "job_id": str(job_id or ""),
            "pid": os.getpid(),
            "drained_at": time.time(),
        }
        # Serialize append+prune across processes (sidecar flock): prune rewrites
        # the file atomically, so an unlocked concurrent append could be dropped.
        lock_fh = None
        if fcntl is not None:
            lock_fh = open(path.with_name(path.name + ".lock"), "a", encoding="utf-8")
            fcntl.flock(lock_fh, fcntl.LOCK_EX)
        try:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            _prune_locked(path)
        finally:
            if lock_fh is not None:
                lock_fh.close()
    except Exception:
        logger.debug("cron worker drain record failed for %s", execution_id, exc_info=True)


def record_drain_after_teardown(execution_id, job_id: str, teardown_confirmed: bool,
                               *, home: Optional[Path] = None) -> None:
    """Teardown-owner site entry point: record when *teardown_confirmed*, never raise.

    Lives in the completion tail, which may run after the tree moved under the process
    (tests/cron/test_completion_tail_imports.py): the package imports this module eagerly
    so the call stays on one generation, and any failure here is logged, never propagated —
    bookkeeping must not depend on a monitoring signal.
    """
    if not teardown_confirmed:
        return
    try:
        record_drain(execution_id, job_id=job_id, home=home)
    except Exception:
        logger.debug("cron worker drain record failed for %s", execution_id, exc_info=True)


def record_drain_if_confirmed(execution_id, job_id: str, teardown_results: list) -> None:
    """Record only when this site owned teardown AND every cleanup confirmed (#125513).

    An empty ``teardown_results`` means this site owns nothing (a live Future or the
    gateway owns teardown) — that owner's own site records. Any False is an abandoned
    or raised cleanup: completion stays unproven, so no record.
    """
    record_drain_after_teardown(execution_id, job_id, bool(teardown_results) and all(teardown_results))


def _prune_locked(path: Path) -> None:
    """Bound the log tail. Caller holds the sidecar lock (or locking is unavailable)."""
    try:
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) <= _PRUNE_BEYOND:
            return
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("\n".join(lines[-_PRUNE_KEEP:]) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        # Monitoring tail only: unbounded growth is preferable to raising into
        # the teardown path that called us.
        logger.debug("cron worker drain prune failed for %s", path, exc_info=True)


def _find_record(execution_id: str, *, home: Optional[Path] = None) -> Optional[dict[str, Any]]:
    if not execution_id:
        return None
    try:
        path = _drain_log_path(home)
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.readlines()
    except Exception:
        logger.debug("cron worker drain log read failed for %s", path, exc_info=True)
        return None
    # Tail-first: the freshest attempts drained last.
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if str(row.get("execution_id") or "") == execution_id:
            return row
    return None


def drain_status(execution_id: str, *, home: Optional[Path] = None) -> dict[str, Any]:
    """Drain status dict for one attempt id.

    ``status`` is ``"drained"`` when a record exists, ``"unknown"`` otherwise
    (pre-signal attempt, worker that died without teardown, or wrong id) —
    never a guess: unknown means "completion unproven", which is exactly the
    state an external deployer must treat as not-safe-to-replace.
    """
    execution_id = str(execution_id or "")
    record = _find_record(execution_id, home=home)
    if record is None:
        return {"execution_id": execution_id, "status": "unknown", "drained": False}
    return {
        "execution_id": execution_id,
        "job_id": record.get("job_id", ""),
        "status": "drained",
        "drained": True,
        "drained_at": record.get("drained_at"),
        "pid": record.get("pid"),
    }


def query_drain(target: str) -> dict[str, Any]:
    """Resolve *target* — an execution id, or a job id (whole-job quiescence).

    For a job id the answer covers every outstanding (non-terminal) attempt of
    that job, not only the newest: ``drained`` requires a teardown record for
    each of them, and the ``outstanding_attempts`` / ``checked_attempts`` /
    ``drained_attempts`` counts are always attached so a caller can tell
    "latest attempt drained" from "job quiescent".
    """
    target = str(target or "").strip()
    if not target:
        return {"target": target, "status": "unknown", "drained": False,
                "reason": "empty target"}

    # The drain log itself is the authoritative index for execution ids: an
    # exact record wins even without a ledger row (e.g. attempts from a worker
    # whose gateway never re-read the ledger, or pruned ledger history).
    status = drain_status(target)
    if status.get("drained"):
        status["target"] = target
        return status

    # Job id: the pause-then-drain flow names the job, not the attempt. The
    # newest attempt can finish while an older timed-out worker is still live,
    # so the job-level gate is WHOLE-JOB: drained only when every outstanding
    # (non-terminal) attempt has a record; the caller gets the counts to tell
    # "latest drained" from "job quiescent" (#125513).
    from cron.executions import get_execution, list_executions
    try:
        if get_execution(target) is not None:
            status["target"] = target
            return status
    except Exception:
        logger.debug("cron execution ledger lookup failed for %s", target, exc_info=True)
    try:
        attempts = list_executions(job_id=target, limit=500)
    except Exception:
        logger.debug("cron execution ledger listing failed for %s", target, exc_info=True)
        attempts = []
    if attempts:
        outstanding = [a for a in attempts if str(a.get("status") or "") not in _TERMINAL_STATES]
        probe = outstanding or attempts[:1]
        records = [r for r in (_find_record(str(a.get("id") or "")) for a in probe) if r is not None]
        status = drain_status(str(probe[0].get("id") or ""))
        status["target"] = target
        status["outstanding_attempts"] = len(outstanding)
        status["checked_attempts"] = len(probe)
        status["drained_attempts"] = len(records)
        if len(records) < len(probe):
            status["status"] = "unknown"
            status["drained"] = False
            status["reason"] = "outstanding attempt without a teardown record"
        return status
    return {"target": target, "status": "unknown", "drained": False,
            "reason": "no execution or job matched"}
