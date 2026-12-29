"""Serialize proposal publication, approval and rejection across Hermes processes."""

from __future__ import annotations

import json

from approval import write_approval as wa
from approval.refinement import backup, guard, patches
from tools import skill_manager_tool as manager
from utils import atomic_json_write


def stage(payload: dict, *, summary: str, origin: str, task_id=None, session_id=None) -> dict:
    candidate = patches.prepare(payload, origin=origin, task_id=task_id, session_id=session_id)
    if candidate is None:
        return wa.stage_write(wa.SKILLS, payload, summary=summary, origin=origin)
    with guard.locked():
        guard.check_stage(candidate)
        record = wa.stage_write(wa.SKILLS, payload, summary=summary, origin=origin,
                                refinement_candidate=candidate)
        try:
            guard.record(candidate, "staged")
        except Exception:
            wa.discard_pending(wa.SKILLS, record["id"])
            raise
        return record


def _check_pending(record: dict) -> None:
    if wa.get_pending(wa.SKILLS, record["id"]) != record:
        raise ValueError("This refinement is no longer pending or changed during review.")


def reject(record: dict) -> bool:
    with guard.locked():
        _check_pending(record)
        guard.reject(record["id"])
        return wa.discard_pending(wa.SKILLS, record["id"])


def approve(record: dict) -> dict:
    with guard.locked():
        _check_pending(record)
        candidate = patches.validated(record)
        if record.get("refinement_apply_state"):
            raise ValueError("An earlier apply may have committed and must not be retried. "
                             f"Check the skill and snapshot {record.get('snapshot')} before rejecting.")
        guard.check_apply(candidate)
        payload = record["payload"]
        ops = payload.get("operations") or [payload]
        with manager._skill_mutation_locks([op["name"] for op in ops]):
            return _apply_locked(record, candidate)


def _apply_locked(record: dict, candidate: dict) -> dict:
    payload = record["payload"]
    path = wa._pending_path(wa.SKILLS, record["id"])
    try:
        steps, targets = patches.revalidate(payload, candidate)
        snapshot = backup.snapshot_targets(targets, candidate_id=candidate["id"])
        # A crash between the write and its receipt must never turn into a second apply.
        atomic_json_write(path, {**record, "refinement_apply_state": "applying", "snapshot": snapshot.name},
                          mode=0o600)
    except Exception:
        guard.record(candidate, "failed")
        raise
    evidence = candidate["evidence"]
    result = json.loads(manager.apply_skill_pending(
        payload, origin=record["origin"], steps=steps,
        task_id=evidence["task_id"], session_id=evidence["session_id"]))
    if not result.get("success"):
        guard.record(candidate, "failed")
        atomic_json_write(path, record, mode=0o600)
        raise ValueError(f"{result.get('error', 'Refinement failed')} (recovery snapshot: {snapshot.name})")
    try:
        guard.record(candidate, "applied")
        if not wa.discard_pending(wa.SKILLS, record["id"]):
            raise RuntimeError("Could not remove the pending record.")
    except Exception as exc:
        raise RuntimeError(f"Applied, but pending record retained. Do not retry. "
                           f"Recovery snapshot: {snapshot.name}. {exc}") from exc
    return {**result, "snapshot": snapshot.name}
