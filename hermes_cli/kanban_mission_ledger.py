"""Bridge Kanban worker lifecycle events into the durable mission ledger.

Kanban's board database remains the task scheduler.  This bridge adds the
restart-safe mission/approval record at the dispatch boundary without opening
the ledger from module import time or duplicating its schema.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional


def _ledger():
    from hermes_cli import mission_ledger

    return mission_ledger


def ledger_path() -> Path:
    """Return the canonical ledger path, with a test/operator override."""
    configured = os.environ.get("HERMES_MISSION_LEDGER_PATH", "").strip()
    if configured:
        return Path(configured)
    return _ledger().default_db_path()


def mission_run_id(board: Optional[str], task_id: str, board_run_id: int | str) -> str:
    board_name = str(board or "default").strip().lower() or "default"
    return f"kanban:{board_name}:{task_id}:{board_run_id}"


def _payload(task: Any, board: Optional[str]) -> dict[str, Any]:
    return {
        "board": str(board or "default"),
        "task_id": str(task.id),
        "board_run_id": int(task.current_run_id),
        "title": str(task.title or ""),
        "assignee": str(task.assignee or ""),
        "workspace_kind": str(task.workspace_kind or ""),
        "model_override": task.model_override,
        "provider_override": task.provider_override,
    }


def _lease_owner(run_id: str) -> str:
    return f"kanban-dispatch:{run_id}"


def create_before_spawn(task: Any, board: Optional[str]) -> str:
    """Insert the mission in ``CREATED`` before a worker can be spawned."""
    if task.current_run_id is None:
        raise ValueError(f"Kanban task {task.id} has no board run id")
    ledger = _ledger()
    run_id = mission_run_id(board, task.id, task.current_run_id)
    return ledger.create_mission(
        run_id=run_id,
        idempotency_key=run_id,
        owner_profile=str(task.assignee or "default"),
        parent_run_id=None,
        payload_hash=ledger.payload_hash(_payload(task, board)),
        path=ledger_path(),
    )


def _transition_if_needed(
    run_id: str,
    state: str,
    *,
    detail: Optional[str] = None,
    error_code: Optional[str] = None,
    evidence_path: Optional[str] = None,
) -> bool:
    ledger = _ledger()
    try:
        mission = ledger.get_mission(run_id, path=ledger_path())
        current = mission["state"]
    except KeyError:
        return False
    if current in {"FAILED_RETRYABLE", "DEAD_LETTER"}:
        return False
    if current == state:
        return True
    ledger.transition(
        run_id,
        state,
        detail=detail,
        error_code=error_code,
        evidence_path=evidence_path,
        actor="kanban",
        lease_token=mission.get("lease_token"),
        path=ledger_path(),
    )
    return True


def mark_dispatched(run_id: str) -> bool:
    if not _transition_if_needed(run_id, "DISPATCHED", detail="worker spawn admitted"):
        raise RuntimeError(f"mission ledger cannot dispatch {run_id}")
    _ledger().acquire_lease(
        run_id,
        _lease_owner(run_id),
        ttl_seconds=120,
        path=ledger_path(),
    )
    return True


def mark_spawn_failed(run_id: str, error: str) -> bool:
    changed = _transition_if_needed(
        run_id,
        "FAILED_RETRYABLE",
        detail=error[:500],
        error_code="spawn_failed",
    )
    try:
        token = _ledger().acquire_lease(
            run_id,
            _lease_owner(run_id),
            ttl_seconds=120,
            path=ledger_path(),
        )
        _ledger().release_lease(run_id, token, path=ledger_path())
    except Exception:
        # The lease may already have expired or been reclaimed by a supervisor.
        pass
    return changed


def acknowledge_worker(board: Optional[str], task_id: str, board_run_id: int) -> bool:
    """ACK before the worker performs gateway/model work."""
    run_id = mission_run_id(board, task_id, board_run_id)
    acknowledged = _transition_if_needed(
        run_id,
        "ACKED",
        detail="worker boot acknowledged",
    )
    if not acknowledged:
        return False
    if not _transition_if_needed(run_id, "RUNNING", detail="worker entered execution"):
        return False
    try:
        token = _ledger().acquire_lease(
            run_id,
            _lease_owner(run_id),
            ttl_seconds=120,
            path=ledger_path(),
        )
        _ledger().heartbeat(run_id, token, ttl_seconds=120, path=ledger_path())
    except Exception:
        return False
    return True


def heartbeat_worker(board: Optional[str], task_id: str, board_run_id: int) -> bool:
    """Refresh the dispatch lease while the worker is waiting on the gateway."""
    run_id = mission_run_id(board, task_id, board_run_id)
    try:
        token = _ledger().acquire_lease(
            run_id,
            _lease_owner(run_id),
            ttl_seconds=120,
            path=ledger_path(),
        )
        _ledger().heartbeat(run_id, token, ttl_seconds=120, path=ledger_path())
        return True
    except Exception:
        return False


def mark_completed(
    board: Optional[str], task_id: str, board_run_id: Optional[int], summary: Optional[str],
) -> bool:
    """Advance a known mission through evidence, verification, and delivery."""
    if board_run_id is None:
        return False
    run_id = mission_run_id(board, task_id, board_run_id)
    try:
        current = _ledger().get_mission(run_id, path=ledger_path())["state"]
    except KeyError:
        return False
    evidence = f"kanban://{board or 'default'}/{task_id}/{board_run_id}"
    # A worker can finish before a reconnecting client has written its ACK. Fill
    # only the missing durable edges; the normal path still records them in order.
    current_to_path = {
        "CREATED": ("DISPATCHED", "ACKED", "RUNNING", "EFFECT", "EVIDENCED", "VERIFIED", "DELIVERED"),
        "DISPATCHED": ("ACKED", "RUNNING", "EFFECT", "EVIDENCED", "VERIFIED", "DELIVERED"),
        "ACKED": ("RUNNING", "EFFECT", "EVIDENCED", "VERIFIED", "DELIVERED"),
        "RUNNING": ("EFFECT", "EVIDENCED", "VERIFIED", "DELIVERED"),
        "EFFECT": ("EVIDENCED", "VERIFIED", "DELIVERED"),
        "EVIDENCED": ("VERIFIED", "DELIVERED"),
        "VERIFIED": ("DELIVERED",),
        "DELIVERED": (),
    }
    # A late result from a failed or dead-lettered worker must never be able to
    # turn a failed mission into a successful delivery.  ``_transition_if_needed``
    # protects individual edges, but an empty path for a terminal failure would
    # otherwise fall through to the lease cleanup and return success.
    if current not in current_to_path:
        return False
    for state in current_to_path.get(current, ()):
        if current == state:
            continue
        if not _transition_if_needed(
            run_id,
            state,
            detail=(summary or "kanban task completed")[:500],
            evidence_path=evidence if state == "EVIDENCED" else None,
        ):
            return False
        current = state
    try:
        token = _ledger().acquire_lease(
            run_id,
            _lease_owner(run_id),
            ttl_seconds=120,
            path=ledger_path(),
        )
        _ledger().release_lease(run_id, token, path=ledger_path())
    except Exception:
        # Completion remains board-authoritative if a lease was already reclaimed.
        pass
    return True


def record_gateway_approval(
    board: Optional[str],
    task_id: str,
    board_run_id: int | str,
    approval_data: dict[str, Any],
    *,
    principal: Optional[str] = None,
) -> Optional[str]:
    """Persist a Kanban worker's gateway approval without storing command text.

    The live approval queue remains the immediate authority. This adds a restart-safe
    audit record and marks the mission as awaiting approval. Only a hash of the command
    and the pattern keys are persisted, so secrets in shell commands never enter the ledger.
    """
    request_id = str(approval_data.get("request_id") or "").strip()
    if not request_id:
        return None
    run_id = mission_run_id(board, task_id, board_run_id)
    ledger = _ledger()
    pattern_keys = [str(value) for value in (approval_data.get("pattern_keys") or [])]
    pattern_key = str(approval_data.get("pattern_key") or "gateway_approval")
    command_digest = ledger.payload_hash(str(approval_data.get("command") or ""))
    request_digest = ledger.payload_hash({
        "command_sha256": command_digest,
        "pattern_key": pattern_key,
        "pattern_keys": pattern_keys,
    })
    approval_id = ledger.record_approval(
        run_id=run_id,
        owner_profile=os.environ.get("HERMES_PROFILE", "default"),
        action=pattern_key,
        idempotency_key=f"gateway:{request_id}",
        request_hash=request_digest,
        principal=principal,
        source="gateway",
        path=ledger_path(),
    )
    try:
        mission = ledger.get_mission(run_id, path=ledger_path())
        if mission["state"] == "RUNNING":
            token = ledger.acquire_lease(
                run_id,
                _lease_owner(run_id),
                ttl_seconds=120,
                path=ledger_path(),
            )
            ledger.transition(
                run_id,
                "AWAITING_APPROVAL",
                detail="gateway approval requested",
                actor="gateway",
                lease_token=token,
                path=ledger_path(),
            )
    except Exception:
        # The approval record is still useful if a supervisor reclaimed the mission
        # between worker admission and the prompt. The live queue must not break.
        pass
    return approval_id


def settle_gateway_approval(
    approval_id: str,
    choice: Optional[str],
    *,
    resolved: bool,
    cancelled: Optional[str] = None,
    principal: Optional[str] = None,
) -> bool:
    """Persist the terminal outcome of a live gateway approval and resume the mission."""
    ledger = _ledger()
    if cancelled:
        status, detail = "CANCELLED", cancelled[:200]
    elif not resolved:
        status, detail = "EXPIRED", "approval timeout"
    elif choice == "deny":
        status, detail = "DENIED", "gateway denied"
    else:
        status, detail = "APPROVED", "gateway approved"
    approval = ledger.get_approval(approval_id, path=ledger_path())
    try:
        ledger.resolve_approval(
            approval_id,
            status,
            detail=detail,
            principal=principal,
            source="gateway",
            path=ledger_path(),
        )
    except Exception:
        # A repeated settle is harmless; the first durable outcome wins.
        current = str(ledger.get_approval(approval_id, path=ledger_path())["status"])
        if current != status:
            raise
    run_id = str(approval["run_id"])
    try:
        mission = ledger.get_mission(run_id, path=ledger_path())
        if mission["state"] == "AWAITING_APPROVAL":
            token = ledger.acquire_lease(
                run_id,
                _lease_owner(run_id),
                ttl_seconds=120,
                path=ledger_path(),
            )
            ledger.transition(
                run_id,
                "RUNNING",
                detail=f"gateway approval {status.lower()}",
                actor="gateway",
                lease_token=token,
                path=ledger_path(),
            )
    except Exception:
        # Mission completion/recovery remains safe if the lease was reclaimed while
        # the approval response was being delivered.
        pass
    return True


__all__ = [
    "acknowledge_worker",
    "create_before_spawn",
    "heartbeat_worker",
    "ledger_path",
    "mark_completed",
    "mark_dispatched",
    "mark_spawn_failed",
    "mission_run_id",
    "record_gateway_approval",
    "settle_gateway_approval",
]
