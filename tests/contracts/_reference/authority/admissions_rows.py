"""Shared row helpers of the admission reference: keys, records, refusals and the steps several verbs run.

An admission row lives in the scope's authority state (``admissions``: id -> dict) with the keys the worker, session-delete and listing references read: ``admission_id``, ``request_id``, ``principal_id``, ``target_session_id``, ``lineage``, ``payload``, ``digest``, ``intent``, ``status``, ``outcome``, ``owner_epoch``, ``generation``, ``seq``. Durable values live in the authority ``meta`` table: the terminal tombstone and identity pointer under :func:`_terminal_key` and :func:`_identity_key` (session retirement writes them), results under :func:`_result_key`, and string keys for the replacement bindings, the API settings, the queue holds and the media and spillover retirement candidates.
"""

from __future__ import annotations

import copy
import json
import time
import sqlite3
from dataclasses import fields
from typing import Any, Mapping

from persistence.authority.admissions import AdmissionRecord, ClaimedAdmission, SteerTransfers
from persistence.authority.vocabulary import STEERING, admission_fingerprint, retry_input
from persistence.core.canonical import canonical_json
from persistence.core.errors import AuthorityRefusal, FenceStale, StaleFenceKind, UnknownExecution

from .._authority import session_runtime
from .._real_text import real_as_text

#: Meta key prefix of a queued replacement binding.
REPLACEMENT_PREFIX = "gateway.queued_replacement.v1."
#: Meta key prefix of an API target's settings.
API_SETTINGS_PREFIX = "gateway.api.settings.v1."
#: Meta key prefix of a session's queue hold (a sorted JSON list of request ids).
QUEUE_HOLD_PREFIX = "gateway.queue_hold.v1."
#: Meta key prefixes of the media and spillover retirement candidates.
MEDIA_PREFIX = "gateway.media.retired.v1."
SPILLOVER_PREFIX = "gateway.spillover.retired.v1."


def _identity_key(principal_id: str, session_id: str, request_id: str) -> tuple[str, str, str, str]:
    """Meta key of the terminal identity pointer (the retired-branch lookup); session retirement writes it."""
    return ("terminal_identity", principal_id, session_id, request_id)


def _terminal_key(admission_id: str) -> tuple[str, str]:
    """Meta key of a terminal admission tombstone; session retirement writes it."""
    return ("terminal_admission", "" + admission_id)


def _wait_key(admission_id: str) -> tuple[str, str]:
    """Meta key of a claim's recorded wait (``record_wait``)."""
    return ("admission_wait", admission_id)


def _result_key(admission_id: str) -> tuple[str, str]:
    """Meta key of a settlement's stored result."""
    return ("admission_result", admission_id)


def _bound_id(value: Any, parameter: int = 1) -> Any:
    """The value SQLite binds for ``value`` (text stays text, an int binds as its text in a TEXT column, a float as SQLite's text cast, a buffer as bytes); an unbindable type raises sqlite3's error."""
    if value is None or isinstance(value, bytes):
        return value
    if isinstance(value, str):
        value.encode("utf-8")
        return value
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, int):
        value = int.__int__(value)
        if not -(2**63) <= value < 2**63:
            raise OverflowError("Python int too large to convert to SQLite INTEGER")
        return str(value)
    if isinstance(value, float):
        return real_as_text(value)
    try:
        return bytes(memoryview(value))
    except TypeError:
        pass
    raise sqlite3.ProgrammingError(f"Error binding parameter {parameter}: type '{type(value).__name__}' is not supported")


def text(value: Any) -> str:
    """A non-empty string of at most 1024 characters, else ``invalid_params``."""
    if not isinstance(value, str) or not value or len(value) > 1024:
        raise AuthorityRefusal("invalid_params")
    return value


def encode(value: Any) -> Any:
    """The canonical round trip of a dict, else ``invalid_params``."""
    return json.loads(canonical_json(value))


def digest(session_id: str, payload: Any, intent: str) -> str:
    """The admission digest stored on the row: target, payload (without the owner's client stamp) and intent."""
    return admission_fingerprint(canonical_target=session_id, payload={"input": retry_input(payload), "intent": intent})


def stale(entity: str, entity_id: Any) -> FenceStale:
    return FenceStale(StaleFenceKind.STALE_GENERATION, entity, str(entity_id))


def revision_conflict(entity_id: Any) -> FenceStale:
    return FenceStale(StaleFenceKind.REVISION_CONFLICT, "session", str(entity_id))


def unknown(entity: str, entity_id: Any) -> UnknownExecution:
    return UnknownExecution(entity, str(entity_id))


def record(row: Mapping[str, Any]) -> AdmissionRecord:
    """The row without its digest and lineage, the payload a detached copy."""
    return AdmissionRecord(
        seq=row["seq"], admission_id=row["admission_id"], request_id=row["request_id"], principal_id=row["principal_id"],
        target_session_id=row["target_session_id"], payload=copy.deepcopy(row["payload"]), intent=row["intent"],
        status=row["status"], outcome=row.get("outcome"), owner_epoch=row.get("owner_epoch"), generation=row.get("generation"),
        started_at=row.get("started_at"),
    )


def _segments(authority: Mapping[str, Any], table: Mapping[str, dict[str, Any]], session_id: str, *, down: bool) -> list[str]:
    """The conversation's rows around ``session_id``: its local receipt's lineage, and the compression chain up to its root or ``down`` to its tip."""
    row = table.get(session_id)
    owner = row["chat_id"] if row is not None and row["chat_id"] else session_id
    lineage = (local_receipt(authority, owner) or {}).get("lineage")
    ids = [session_id, *(lineage if isinstance(lineage, list) and session_id in (owner, *lineage) else ()), *([owner] if isinstance(lineage, list) and session_id in lineage else ())]
    seen, frontier = set(), [session_id]
    while frontier:
        current = frontier.pop()
        if current in seen:
            continue
        seen.add(current)
        for child in table.values():
            parent = table.get(child["parent_session_id"]) if child["parent_session_id"] else None
            if (parent is None or parent["end_reason"] != "compression" or child["source"] == "tool"
                    or parent["session_id"] in [child["model_config"].get(key) for key in ("_branched_from", "_delegate_from", "_reset_from")]):
                continue
            if down and parent["session_id"] == current:
                frontier.append(child["session_id"])
            elif not down and child["session_id"] == current:
                frontier.append(parent["session_id"])
    return list(dict.fromkeys([*ids, *seen]))


def running_claim_started_at(authority: Mapping[str, Any], table: Mapping[str, dict[str, Any]], session_id: str) -> float | None:
    """The start of the claim now running on the conversation ``session_id`` belongs to."""
    targets = _segments(authority, table, session_id, down=False)
    return min((row["started_at"] for row in authority["admissions"].values()
                if row["status"] == "started" and row["target_session_id"] in targets and row.get("started_at") is not None), default=None)


def sync_turn_clock(authority: Mapping[str, Any], scope_tables: Mapping[str, Any], session_id: str) -> None:
    """An admission of ``session_id`` moved into or out of ``started``: its open rows read the running claim's start, or none."""
    table = scope_tables.get("sessions", {})
    started_at = running_claim_started_at(authority, table, session_id)
    for sid in _segments(authority, table, session_id, down=True):
        if sid in table and table[sid]["ended_at"] is None:
            table[sid]["turn_started_at"] = started_at


def reopen_row(authority: Mapping[str, Any], table: Mapping[str, dict[str, Any]], row: dict[str, Any]) -> None:
    """Clear the row's end stamp: it reads the running claim's start, else an ended row gets no clock and an open one keeps its own."""
    started_at = running_claim_started_at(authority, table, row["session_id"])
    if started_at is not None or row["ended_at"] is not None:
        row["turn_started_at"] = started_at
    row.update(ended_at=None, end_reason=None)


def claimed(row: Mapping[str, Any], mark: int, queued_owner_epoch: Any, batch: tuple[ClaimedAdmission, ...] = ()) -> ClaimedAdmission:
    base = record(row)
    return ClaimedAdmission(**{f.name: getattr(base, f.name) for f in fields(AdmissionRecord)}, transcript_mark=mark, queued_owner_epoch=queued_owner_epoch,
                            batch=batch)


def execution_rows(authority: Mapping[str, Any], row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every live member of ``row``'s execution in FIFO order: the started or unknown rows on its target at its ``(owner_epoch, generation)``."""
    if row.get("generation") is None:
        return [row]  # type: ignore[list-item]
    return [other for other in rows_by_seq(authority) if other["target_session_id"] == row["target_session_id"] and other["status"] in ("started", "unknown")
            and other.get("owner_epoch") == row.get("owner_epoch") and other["generation"] == row["generation"]] or [row]  # type: ignore[list-item]


def admission(authority: Mapping[str, Any], admission_id: Any) -> dict[str, Any]:
    """The live row, else its tombstone, else ``not_found``."""
    row = authority["admissions"].get(_bound_id(admission_id))
    if row is None:
        row = authority["meta"].get(_terminal_key(admission_id))
    if row is None:
        raise AuthorityRefusal("not_found")
    return row


def lookup(authority: Mapping[str, Any], admission_id: Any) -> dict[str, Any] | None:
    try:
        return admission(authority, admission_id)
    except AuthorityRefusal:
        return None


def require_session(tables: Mapping[str, Any], session_id: Any) -> dict[str, Any]:
    """The session row, else ``not_found``."""
    row = tables.get("sessions", {}).get(_bound_id(session_id))
    if row is None:
        raise AuthorityRefusal("not_found")
    return row


def current_claim(authority: Mapping[str, Any], tables: Mapping[str, Any], epoch: int, admission_id: Any, generation: Any) -> dict[str, Any]:
    """The admission row while ``(epoch, generation)`` is its live claim (``settle``'s fence), else a stale-generation refusal."""
    row = admission(authority, admission_id)
    target = row["target_session_id"]
    require_session(tables, target)
    if (row["status"] != "started" or row["owner_epoch"] != epoch or type(generation) is not int or row["generation"] != generation
            or session_runtime(authority, target)["generation"] != generation):
        raise stale("admission", admission_id)
    return row


def drop_wait(authority: dict[str, Any], *admission_ids: str) -> None:
    """Drop each admission's recorded wait (``record_wait``), if any."""
    for admission_id in admission_ids:
        authority["meta"].pop(_wait_key(admission_id), None)


def rows_by_seq(authority: Mapping[str, Any]) -> list[dict[str, Any]]:
    return sorted(authority["admissions"].values(), key=lambda row: row["seq"])


def session_rows(authority: Mapping[str, Any], session_id: Any) -> list[dict[str, Any]]:
    sid = _bound_id(session_id)
    return [row for row in rows_by_seq(authority) if row["target_session_id"] == sid]


def held_requests(authority: Mapping[str, Any], session_id: Any) -> frozenset[str]:
    """The request ids of the session's queue hold."""
    sid = str(_bound_id(session_id))
    return frozenset(json.loads(authority["meta"].get(QUEUE_HOLD_PREFIX + sid, "[]")))


def add_held(authority: dict[str, Any], session_id: Any, request_ids: Any) -> frozenset[str]:
    """Add ``request_ids`` to the session's queue hold; the whole hold."""
    sid = str(_bound_id(session_id))
    held = held_requests(authority, sid) | frozenset(request_ids)
    if held:
        authority["meta"][QUEUE_HOLD_PREFIX + sid] = json.dumps(sorted(held))
    return held


def release_hold(authority: dict[str, Any], session_id: Any) -> bool:
    """Clear the session's queue hold; True when one was held."""
    sid = str(_bound_id(session_id))
    return authority["meta"].pop(QUEUE_HOLD_PREFIX + sid, None) is not None


def bump_revision(authority: dict[str, Any], session_id: str) -> None:
    session_runtime(authority, session_id)["revision"] += 1


def max_message_id(tables: Mapping[str, Any]) -> int:
    """The highest message id over every session, 0 when there is none."""
    transcripts = tables.get("messages", {}).get("transcripts", {})
    return max((row.id for transcript in transcripts.values() for row in transcript.rows), default=0)


def retire_workers(authority: dict[str, Any], row: Mapping[str, Any], owner_epoch: Any) -> None:
    """The workers at the row's generation and ``owner_epoch`` on its target or its lineage tail go terminal."""
    lineage = row.get("lineage") or [row["target_session_id"]]
    targets = {row["target_session_id"], lineage[-1]}
    for worker in authority["workers"].values():
        if worker["session_id"] in targets and worker["generation"] == row["generation"] and worker["owner_epoch"] == owner_epoch:
            worker["status"] = "terminal"


def requeue_transfer(authority: dict[str, Any], admission_id: Any, epoch: int, generation: Any) -> bool:
    """Requeue a steering transfer still terminal at this epoch and generation; whether it was requeued."""
    row = authority["admissions"].get(_bound_id(admission_id))
    if row is None or not (row["status"] == "terminal" and row["outcome"] == STEERING and row["owner_epoch"] == epoch and row["generation"] == generation):
        return False
    row.update(status="queued", outcome=None, generation=None)
    return True


def settle_transfers(authority: dict[str, Any], *, epoch: int, generation: Any, transfers: SteerTransfers | None, outcome: str) -> None:
    """Settle steering transfers: an undelivered one is requeued, a delivered one's outcome becomes ``steered`` when the turn completed, else ``interrupted``."""
    for admission_id, delivered in (transfers or {}).items():
        if not delivered:
            requeue_transfer(authority, admission_id, epoch, generation)
            continue
        row = authority["admissions"].get(_bound_id(admission_id))
        if row is not None and row["status"] == "terminal" and row["outcome"] == STEERING and row["owner_epoch"] == epoch and row["generation"] == generation:
            row["outcome"] = "steered" if outcome == "completed" else "interrupted"
            if outcome != "completed":
                authority["meta"][_evidence_key(row["admission_id"])] = (
                    delivered if delivered in ("consumed", "needs_confirmation", "unknown") else "unknown")


def _evidence_key(admission_id: str) -> tuple[str, str]:
    """Meta key of an interrupted transfer's delivery evidence."""
    return ("steer_evidence", admission_id)


def now() -> float:
    return time.time()


def physical_target(store: Any, authority: Mapping[str, Any], tables: Mapping[str, Any], session_id: str) -> str:
    """The binding receipt's current segment, else the id itself (the binding reference's lineage walk over this view)."""
    from .bindings import resolve_physical_target

    return resolve_physical_target(store, store.scope, authority, tables, session_id)


def chain_tip(store: Any, tables: Mapping[str, Any], session_id: str) -> str:
    """The tip of the compression continuation walk, ``admission_conflict`` on a cycle or past 100 steps."""
    sessions = tables.get("sessions", {})
    if session_id not in sessions:
        raise AuthorityRefusal("not_found")
    chain = [session_id]
    for _ in range(100):
        child = store.lineage._chain_step(store.scope, sessions, chain[-1])
        if child is None:
            return chain[-1]
        if child in chain:
            raise AuthorityRefusal("admission_conflict")
        chain.append(child)
    raise AuthorityRefusal("admission_conflict")


def runtime_lineage(store: Any, authority: Mapping[str, Any], tables: Mapping[str, Any], session_id: str) -> set[str]:
    """The session, its physical target, its local owner when the owner's receipt lineage holds it, and every compression relative of those."""
    targets = {session_id, physical_target(store, authority, tables, session_id)}
    sessions = tables.get("sessions", {})
    owner = (sessions.get(session_id) or {}).get("chat_id")
    if owner:
        receipt = local_receipt(authority, owner)
        if receipt is not None and session_id in receipt.get("lineage", [owner]):
            targets.update({owner, physical_target(store, authority, tables, owner)})
    expanded: set[str] = set()
    for sid in targets:
        expanded.update(store.sessions._lineage_ids(sessions, sid) if sid in sessions else {sid})
    return targets | expanded


def local_receipt(authority: Mapping[str, Any], session_id: str) -> dict[str, Any] | None:
    """The local policy receipt the binding reference stores for ``session_id``."""
    from .bindings import _RECEIPT_PREFIX

    return authority["meta"].get(_RECEIPT_PREFIX + session_id)


def local_lineage_owner(authority: Mapping[str, Any], tables: Mapping[str, Any], session_id: str) -> str:
    """The row's local owner (its ``chat_id``) when the owner's receipt lineage holds the row, else the id itself."""
    row = tables.get("sessions", {}).get(session_id)
    owner = row.get("chat_id") if row else None
    if not owner or owner == session_id:
        return session_id
    receipt = local_receipt(authority, owner)
    lineage = receipt.get("lineage") if isinstance(receipt, dict) else None
    return owner if isinstance(lineage, list) and session_id in lineage else session_id
