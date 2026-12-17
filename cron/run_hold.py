"""Cooperative hold of one live cron AGENT attempt between tool calls.

A hold never stops anything already running: the tool in flight, its subprocesses and any
background work the run started all keep going. The run honours the hold at its next tool
boundary (before the next sequential call or concurrent batch), and only THEN records it as
held, so a hold requested mid-tool reads "pending" until that tool has finished. The job's
schedule is never touched; this is about one attempt, not future fires.

Transport mirrors ``cron/cancellation.py``: the requester usually lives in another process
(CLI, Desktop backend) than the attempt's owner (detached worker or gateway), so the protocol is
files keyed by EXECUTION id, one writer per file:

- ``<id>.hold``   request ``{hold_id, hold_seconds, reason, requested_at}``; requester, first wins.
- ``<id>.resume`` ``{hold_id}``; requester. Matches one hold only, so it releases it at most once.
- ``<id>.state``  the run's own record ``{hold_id, state, acked_at, expires_at, heartbeat_at}``.

While held the run keeps its claim alive (fire-claim heartbeat thread, ledger progress stamps,
activity touches for the inactivity watchdog) but only up to the hold's expiry; an unresumed
hold then stops the attempt as cancelled, never silently continues it. Losing ownership or a
cancel while held stops the attempt too; a hold whose owner vanished reads ``unknown`` and can
never be resumed, so nothing replays.
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

from hermes_constants import get_hermes_home
from utils.files import atomic_json_write, read_json_or_empty

from cron.cancellation import _publish_first, cancel_requested, request_cancel
from cron.executions import _owner_is_live, cancellable_execution, get_execution

logger = logging.getLogger(__name__)

DEFAULT_HOLD_SECONDS = 15 * 60
MAX_HOLD_SECONDS = 60 * 60
MIN_HOLD_SECONDS = 30
_POLL_SECONDS = 1.0
# A held run rewrites heartbeat_at every poll; silence this long means nobody is honouring it.
_STALE_HEARTBEAT_SECONDS = 30.0
_FILE_TTL_SECONDS = 24 * 3600

# Run-written states. ``held`` is the only non-terminal one.
HELD = "held"
TERMINAL_STATES = frozenset({"resumed", "withdrawn", "expired", "cancelled", "owner_lost", "not_reached"})


def _holds_dir() -> Path:
    """Resolved per call so a multiplexed gateway never writes into another profile's home."""
    return get_hermes_home().resolve() / "cron" / "holds"


def _path(execution_id: str, suffix: str) -> Path:
    execution_id = str(execution_id or "").strip()
    if not execution_id or "/" in execution_id or "\\" in execution_id or execution_id in {".", ".."}:
        raise ValueError(f"Not a usable execution id: {execution_id!r}")
    return _holds_dir() / f"{execution_id}.{suffix}"


def _now() -> float:
    return time.time()


def _iso(ts: Optional[float]) -> Optional[str]:
    return None if ts is None else datetime.fromtimestamp(ts, tz=UTC).isoformat()


def _read(execution_id: str, suffix: str) -> dict:
    with contextlib.suppress(ValueError):
        return read_json_or_empty(_path(execution_id, suffix))
    return {}


def _unlink(execution_id: str, suffix: str) -> None:
    with contextlib.suppress(ValueError, OSError):
        _path(execution_id, suffix).unlink(missing_ok=True)


def _prune_stale_files() -> None:
    cutoff = _now() - _FILE_TTL_SECONDS
    with contextlib.suppress(OSError):
        for entry in _holds_dir().iterdir():
            with contextlib.suppress(OSError):
                if entry.stat().st_mtime < cutoff:
                    entry.unlink()


# ── requester side ──────────────────────────────────────────────────────────


def _clamp_hold_seconds(hold_seconds: Optional[float]) -> int:
    if hold_seconds is None:
        return DEFAULT_HOLD_SECONDS
    return int(min(MAX_HOLD_SECONDS, max(MIN_HOLD_SECONDS, float(hold_seconds))))


def request_hold(job_id: str, *, hold_seconds: Optional[float] = None,
                 reason: Optional[str] = None) -> dict[str, Any]:
    """Ask the job's live agent attempt to hold before its next tool. Idempotent per attempt.

    Accepted means PENDING, not held: the run acknowledges at its next tool boundary.
    """
    from cron.jobs import get_job

    job = get_job(job_id)
    if job is None:
        return {"success": False, "accepted": False, "error": "unknown_job",
                "detail": f"No job {job_id!r}."}
    if job.get("no_agent"):
        return {"success": False, "accepted": False, "error": "not_an_agent_run",
                "detail": "Script-only jobs have no tool boundary to hold at; use cancel instead."}
    record = cancellable_execution(job_id)
    if record is None:
        return {"success": True, "accepted": False, "execution_id": None, "state": "none",
                "detail": "No run of this job is in flight; nothing to hold."}
    execution_id = record["id"]
    if cancel_requested(execution_id):
        return {"success": False, "accepted": False, "execution_id": execution_id,
                "error": "cancel_pending", "detail": "This run is already being cancelled."}
    current = hold_status(execution_id)
    if current["state"] in ("pending", HELD):
        return {"success": True, "accepted": True, **current}
    if current["state"] == "unknown":
        return {"success": False, "accepted": False, "error": "owner_unknown", **current}
    body = {"hold_id": uuid.uuid4().hex, "hold_seconds": _clamp_hold_seconds(hold_seconds),
            "reason": (reason or "").strip(), "requested_at": _iso(_now())}
    path = _path(execution_id, "hold")
    path.parent.mkdir(parents=True, exist_ok=True)
    _publish_first(path, json.dumps(body).encode("utf-8"))
    _prune_stale_files()
    # A concurrent request may have won the create: report whichever hold is on disk.
    return {"success": True, "accepted": True, **hold_status(execution_id)}


def resume_hold(execution_id: str, hold_id: str) -> dict[str, Any]:
    """Release one hold. ``hold_id`` binds the resume to that hold, so it takes effect once.

    Before the run acknowledged it, this withdraws the request (the run never stops). A hold
    whose owner is gone is refused: its outcome is unknown and it is never replayed.
    """
    current = hold_status(execution_id)
    if current.get("hold_id") != hold_id:
        return {"success": False, "resumed": False, "error": "hold_mismatch", **current,
                "detail": "That hold is not the current hold of this run."}
    if current["state"] not in ("pending", HELD):
        return {"success": current["state"] == "resumed", "resumed": False, **current,
                "detail": f"Hold is already {current['state']}; nothing to resume."}
    path = _path(execution_id, "resume")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(path, {"hold_id": hold_id, "requested_at": _iso(_now())})
    return {"success": True, "resumed": True, **current,
            "detail": "Resume sent; the run continues at its next check."}


def hold_status(execution_id: str) -> dict[str, Any]:
    """One attempt's hold as clients should render it.

    ``pending`` (requested, tool may still be running), ``held`` (run acknowledged at a tool
    boundary, nothing new starts), a terminal run-written state, ``unknown`` (held but the owner
    stopped answering), or ``none``.
    """
    request = _read(execution_id, "hold")
    state = _read(execution_id, "state")
    hold_id = request.get("hold_id") or state.get("hold_id")
    out: dict[str, Any] = {"execution_id": execution_id, "hold_id": hold_id,
                           "reason": request.get("reason") or None,
                           "requested_at": request.get("requested_at"),
                           "acked_at": None, "expires_at": None, "heartbeat_at": None}
    if state and state.get("hold_id") == hold_id:
        out.update({k: state.get(k) for k in ("acked_at", "expires_at", "heartbeat_at")})
        run_state = state.get("state")
    else:
        run_state = None
    if not hold_id:
        return {**out, "state": "none"}
    if run_state in TERMINAL_STATES:
        return {**out, "state": run_state, "detail": state.get("detail")}
    row = get_execution(execution_id)
    if row is None or row.get("status") not in ("claimed", "running"):
        # The attempt ended (or its row is gone) before honouring the hold.
        ended = row.get("status") if row else "missing"
        return {**out, "state": "unknown" if run_state == HELD else "not_reached",
                "detail": f"The run ended ({ended}) while the hold was {run_state or 'pending'}."}
    if run_state == HELD:
        beat = state.get("heartbeat_epoch") or 0.0
        owner_live = _owner_is_live(int(row["pid"]), row.get("process_started_at"))
        if not owner_live or _now() - float(beat) > _STALE_HEARTBEAT_SECONDS:
            return {**out, "state": "unknown",
                    "detail": "The held run stopped reporting; its outcome is unknown and it will not be replayed."}
        return {**out, "state": HELD,
                "detail": "Held before its next tool. Work already started (subprocesses, "
                          "background jobs) keeps running."}
    return {**out, "state": "pending",
            "detail": "Hold requested; the current tool keeps running and the run holds before the next one."}


# ── run side ────────────────────────────────────────────────────────────────


class ToolBoundaryHold:
    """Installed on the attempt's agent as ``_tool_boundary_gate``; called on the agent thread at
    each tool boundary (no tool of this agent in flight). Blocks while held; on cancel, owner loss
    or expiry it interrupts the agent and returns, so the executor skips the pending calls."""

    def __init__(self, execution_id: str, agent: Any, cancel_event: Any = None, *,
                 poll_seconds: float = _POLL_SECONDS):
        self.execution_id = str(execution_id)
        self.agent = agent
        self.cancel_event = cancel_event
        self.poll_seconds = poll_seconds

    def _write_state(self, hold_id: str, state: str, **fields: Any) -> None:
        body = {"hold_id": hold_id, "state": state, "heartbeat_at": _iso(_now()),
                "heartbeat_epoch": _now(), **fields}
        try:
            path = _path(self.execution_id, "state")
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json_write(path, body)
        except (OSError, ValueError):
            logger.warning("cron hold %s: could not record state %s", self.execution_id, state, exc_info=True)

    def _touch(self, desc: str) -> None:
        touch = getattr(self.agent, "_touch_activity", None)
        if callable(touch):
            with contextlib.suppress(Exception):
                touch(desc)

    def _interrupt(self, message: str) -> None:
        interrupt = getattr(self.agent, "interrupt", None)
        if callable(interrupt):
            with contextlib.suppress(Exception):
                interrupt(message)

    def _resume_matches(self, hold_id: str) -> bool:
        resume = _read(self.execution_id, "resume")
        if resume and resume.get("hold_id") != hold_id:
            _unlink(self.execution_id, "resume")  # a stale resume for an earlier hold
            return False
        return bool(resume)

    def _release(self, hold_id: str, state: str, **fields: Any) -> None:
        self._write_state(hold_id, state, **fields)
        _unlink(self.execution_id, "resume")
        _unlink(self.execution_id, "hold")

    def __call__(self) -> None:
        request = _read(self.execution_id, "hold")
        hold_id = request.get("hold_id")
        if not hold_id:
            return
        if self._resume_matches(hold_id):
            self._release(hold_id, "withdrawn", detail="Resumed before the run reached a tool boundary.")
            return
        if self.cancel_event is not None and self.cancel_event.is_set():
            return  # the executor's interrupt path owns this stop
        hold_seconds = _clamp_hold_seconds(request.get("hold_seconds"))
        acked = _now()
        stamps = {"acked_at": _iso(acked), "expires_at": _iso(acked + hold_seconds)}
        self._write_state(hold_id, HELD, **stamps)
        self._touch("held before next tool (operator hold)")
        while True:
            if self.cancel_event is not None and self.cancel_event.is_set():
                operator = cancel_requested(self.execution_id)
                self._release(hold_id, "cancelled" if operator else "owner_lost", **stamps,
                              detail="Cancelled while held." if operator else
                              "Run ownership was lost while held; the attempt is not replayed.")
                self._interrupt("Cron run stopped while held")
                return
            if self._resume_matches(hold_id):
                self._release(hold_id, "resumed", **stamps, resumed_at=_iso(_now()))
                self._touch("resumed after operator hold")
                return
            if _now() >= acked + hold_seconds:
                request_cancel(self.execution_id, reason=f"hold expired after {hold_seconds}s without resume")
                self._release(hold_id, "expired", **stamps,
                              detail="Hold expired without resume; the run was stopped, not continued.")
                self._interrupt("Cron hold expired without resume")
                return
            if getattr(self.agent, "_interrupt_requested", False):
                self._release(hold_id, "cancelled", **stamps, detail="Interrupted while held.")
                return
            # Keep the owned run visibly alive: watchdog + progress stamps read this activity.
            self._write_state(hold_id, HELD, **stamps)
            self._touch("held before next tool (operator hold)")
            time.sleep(self.poll_seconds)

    def finish(self) -> None:
        """Run ended: an unacknowledged request becomes ``not_reached``, never a stale pending."""
        request = _read(self.execution_id, "hold")
        hold_id = request.get("hold_id")
        if hold_id and _read(self.execution_id, "state").get("hold_id") != hold_id:
            self._release(hold_id, "not_reached", detail="The run ended before another tool started.")
        else:
            _unlink(self.execution_id, "hold")
            _unlink(self.execution_id, "resume")


def held_run(agent: Any, job: dict, cancel_event: Any = None):
    """``agent.run_conversation`` with this attempt's hold gate installed for the run's lifetime."""
    execution_id = str(job.get("execution_id") or "")
    if not execution_id:
        return agent.run_conversation
    gate = ToolBoundaryHold(execution_id, agent, cancel_event)

    def run(*args: Any, **kwargs: Any):
        agent._tool_boundary_gate = gate
        try:
            return agent.run_conversation(*args, **kwargs)
        finally:
            agent._tool_boundary_gate = None
            try:
                gate.finish()
            except Exception:
                logger.warning("cron hold %s: could not settle the hold record", execution_id, exc_info=True)

    return run
