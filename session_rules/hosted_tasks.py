"""The pure driver-task rules the store applies inside its driver, work-record and policy transactions, shared by the gateway and every backend.

The task payload normalization with its field sets and limits, the bound task manifest and the task input context. ``DriverValidationError`` is the persistence contract's class, and ``TASK_STATUSES`` and ``TERMINAL_STATUSES`` live with the contract in ``persistence.gateway.hosted_rooms``. Standard library, ``persistence.gateway.hosted_rooms`` and the sibling ``session_rules`` modules only.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from functools import partial
from typing import Any

from persistence.gateway.hosted_rooms import DriverValidationError, InvalidTaskTransitionError
from session_rules.hosted_attachments import validate_task_manifest
from session_rules.hosted_rooms import bounded_int, compact_json, identifier, text


MAX_IDENTIFIER_CHARS = 128
MAX_PROMPT_BYTES = 128 * 1024
MAX_RESULT_JSON_BYTES = 256 * 1024
TERMINAL_TASK_RETENTION_SECONDS = 30 * 24 * 60 * 60
MAX_RETAINED_TERMINAL_TASKS = 2048
MAX_TASK_PRUNE_BATCH = 1000

# Why a turn was deferred: nothing was ever sent to its member, whose machine did not answer first. The member
# has not seen the turn's messages, so its next turn carries them.
NOT_REACHED_REASON = "member_not_reached"


def seen_through(kind: str, payload: Mapping[str, Any]) -> int:
    """The last message a member saw, from its turn's outcome row. Only a turn never sent about a room's first
    messages carries that reason in the log: its member saw none, and the row cannot hold a zero (an older
    Hermes reads it as having seen the first)."""
    if kind == "turn.deferred" and payload.get("reason") == NOT_REACHED_REASON:
        return 0
    return int(payload.get("seen_through_seq") or 0)


_TASK_PAYLOAD_REQUIRED_FIELDS = frozenset({"target_profile", "prompt", "source_event_seq"})
HOST_ORCHESTRATION_TASK_FIELDS = ("room_followup", "peer_handoff_seqs", "parallel_members", "host_assignment")
_TASK_PAYLOAD_OPTIONAL_FIELDS = frozenset({
    "target_member_id", "input_context", "attachments", "lead_routing", *HOST_ORCHESTRATION_TASK_FIELDS})


_identifier = partial(identifier, error=DriverValidationError, max_chars=MAX_IDENTIFIER_CHARS)
_bounded_int = partial(bounded_int, error=DriverValidationError)


MAX_TASK_INPUT_EVENTS = 128


def validate_delegation_ids(ids):
    if not isinstance(ids, list) or not 1 <= len(ids) <= 128:
        raise DriverValidationError("invalid room delegation IDs")
    normalized = [_identifier(item, label="delegation_id") for item in ids]
    if ids != sorted(set(normalized)):
        raise DriverValidationError("room delegation IDs must be sorted and unique")
    return ids


def validate_room_followup(value, *, receipt=False):
    fields = ({"delegation_ids", "ready"} if receipt else
              {"delegation_ids", "task_id", "thread_id", "turn_id", "execution_generation"})
    if not isinstance(value, dict) or set(value) != fields:
        raise DriverValidationError("invalid room follow-up")
    ids = validate_delegation_ids(value["delegation_ids"])
    if receipt:
        if type(value["ready"]) is not bool:
            raise DriverValidationError("invalid room follow-up readiness")
    else:
        for field in ("task_id", "thread_id", "turn_id"):
            if _identifier(value[field], label=f"originating room {field}") != value[field]:
                raise DriverValidationError(f"invalid originating room {field}")
        if type(value["execution_generation"]) is not int or value["execution_generation"] < 1:
            raise DriverValidationError("invalid originating room task generation")
    return {**value, "delegation_ids": ids}


def followup_receipt(value: Any) -> dict[str, Any] | None:
    """An invalid optional descriptor cannot block settlement of the room reply."""
    try:
        return validate_room_followup(value, receipt=True)
    except DriverValidationError:
        return None


def validate_task_input(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"watermark", "event_seqs"}:
        raise ValueError("invalid task input context")
    watermark = value["watermark"]
    seqs = value["event_seqs"]
    if type(watermark) is not int or watermark < 0:
        raise ValueError("invalid task input watermark")
    if not isinstance(seqs, list) or not 1 <= len(seqs) <= MAX_TASK_INPUT_EVENTS:
        raise ValueError("task input context exceeded its bound")
    previous = watermark
    for seq in seqs:
        if type(seq) is not int or not previous < seq <= 2**63 - 1:
            raise ValueError(
                "task input sequences must be increasing after the watermark"
            )
        previous = seq
    return {"watermark": watermark, "event_seqs": list(seqs)}


def validate_bound_task_manifest(value: Any) -> list[dict[str, Any]]:
    """Validate store metadata plus the exact source event for each task input."""
    if not isinstance(value, list) or not value:
        raise DriverValidationError("attachments must be a non-empty list")
    if any(not isinstance(item, Mapping) or "event_id" not in item for item in value):
        raise DriverValidationError("task attachment requires event_id")
    event_ids = [_identifier(item["event_id"], label="attachment event_id") for item in value]
    try:
        manifest = validate_task_manifest([
            {key: val for key, val in item.items() if key != "event_id"} for item in value])
    except ValueError as exc:
        raise DriverValidationError(str(exc)) from exc
    return [{**item, "event_id": event_id} for item, event_id in zip(manifest, event_ids)]


MAX_PARALLEL_MEMBERS = 6


def validate_host_assignment(value):
    marker = value["host_assignment"]
    if (not isinstance(marker, dict) or set(marker) != {"seq", "phase"}
            or type(marker["seq"]) is not int or not value["source_event_seq"] < marker["seq"] <= 2**63-1
            or marker["phase"] not in ("member", "return")
            or ("parallel_members" in value and marker["phase"] != "member")):
        raise DriverValidationError("invalid host assignment")
    return dict(marker)


def validate_handoff_input(value):
    try:
        seqs = validate_task_input({"watermark": 0, "event_seqs": value["peer_handoff_seqs"]})["event_seqs"]
        context = validate_task_input(value.get("input_context"))
    except ValueError as exc:
        raise DriverValidationError(str(exc)) from exc
    if not set(seqs) <= set(context["event_seqs"]) or any(k in value for k in (
            "room_followup", "parallel_members", "host_assignment", "lead_routing")):
        raise DriverValidationError("handoff receipt must match a dedicated frozen public input")
    return seqs


def validate_parallel_members(value):
    members = value["parallel_members"]
    context = value.get("input_context")
    seqs = context.get("event_seqs") if isinstance(context, dict) else None
    boundary = seqs[-1] if isinstance(seqs,list) and seqs else None
    marker = value.get("host_assignment")
    valid_boundary = marker and type(boundary) is int and value["source_event_seq"] < boundary < marker["seq"]
    if (not isinstance(members, list) or not 1 <= len(members) <= MAX_PARALLEL_MEMBERS
            or not all(isinstance(m, str) for m in members) or len(set(members)) != len(members)
            or value.get("target_member_id") not in members or "lead_routing" in value or "room_followup" in value
            or not isinstance(context, dict) or not isinstance(context.get("event_seqs"), list)
            or not valid_boundary):
        raise DriverValidationError("parallel members must be unique and include the assigned member at the source boundary")
    return [_identifier(m, label="parallel member") for m in members]


def normalize_task_payload(value: Any) -> tuple[dict[str, Any], str, str]:
    if not isinstance(value, dict):
        raise DriverValidationError("payload must be an object")
    unknown = set(value) - _TASK_PAYLOAD_REQUIRED_FIELDS - _TASK_PAYLOAD_OPTIONAL_FIELDS
    missing = _TASK_PAYLOAD_REQUIRED_FIELDS - set(value)
    if unknown:
        raise DriverValidationError(f"unknown payload fields: {', '.join(sorted(unknown))}")
    if missing:
        raise DriverValidationError(f"missing payload fields: {', '.join(sorted(missing))}")
    target_profile = _identifier(value["target_profile"], label="target_profile")
    prompt = text(value["prompt"], error=DriverValidationError, label="prompt", max_bytes=MAX_PROMPT_BYTES, strip=False)
    source_event_seq = _bounded_int(
        value["source_event_seq"], message="source_event_seq must be a positive integer", low=1)
    normalized = {"target_profile": target_profile, "prompt": prompt, "source_event_seq": source_event_seq}
    if "host_assignment" in value:
        normalized["host_assignment"] = validate_host_assignment(value)
    if "peer_handoff_seqs" in value:
        normalized["peer_handoff_seqs"] = validate_handoff_input(value)
    if "parallel_members" in value:
        normalized["parallel_members"] = validate_parallel_members(value)
    if "room_followup" in value:
        normalized["room_followup"] = validate_room_followup(value["room_followup"])
    if "input_context" in value:
        try:
            normalized["input_context"] = validate_task_input(value["input_context"])
        except ValueError as exc:
            raise DriverValidationError(str(exc)) from exc
    if "target_member_id" in value:
        normalized["target_member_id"] = _identifier(value["target_member_id"], label="target_member_id")
    if "attachments" in value:
        normalized["attachments"] = validate_bound_task_manifest(value["attachments"])
    if "lead_routing" in value:
        # Present only on a lead's routing turn, and then exactly true: absence is an ordinary member turn.
        if value["lead_routing"] is not True:
            raise DriverValidationError("lead_routing must be true when present")
        normalized["lead_routing"] = True
    encoded = compact_json(normalized)
    return normalized, encoded, hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def validate_assignment_batch(tasks):
    """A host's frozen assignments are admitted together for one room, source and complete roster."""
    if not 1 <= len(tasks) <= MAX_PARALLEL_MEMBERS:
        raise DriverValidationError("host assignment must contain a bounded batch of room tasks")
    first, payload = tasks[0]
    members = payload.get("parallel_members")
    if (not isinstance(members, list) or [p.get("target_member_id") for _, p in tasks] != members
            or any((identity.room_id, identity.thread_id) != (first.room_id, first.thread_id)
                   or any(p.get(field) != payload.get(field)
                          for field in ("host_assignment", "source_event_seq", "parallel_members"))
                   for identity, p in tasks)):
        raise DriverValidationError("host assignment tasks must match one room, source and complete roster")


def check_parallel_start(row, ordered):
    """Rows are the store's small (thread, source, ordered members, member, status) projections."""
    target = row[3]
    first = next((r for r in ordered if r[4] == "queued"), None)
    if first is None or first[:3] != row[:3]:
        raise InvalidTaskTransitionError("task is not next in the hosted room event order")
    for other in ordered:
        if other[4] in {"running", "indeterminate", "stopping"} and (
                other[:3] != row[:3] or other[3] == target or other[4] == "stopping"):
            raise InvalidTaskTransitionError("room recovery must resolve the prior task before starting new work")
