"""Pure partitioning, result splicing, and rendering for mixed tool-call batches.

Correlate all remote results by original call position, never wire ``index``.
Every error entry says where the call stopped (``outcome``), so a refusal is never read as a lost reply.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from tools.connectors.gateway.errors import GatewayAuthError, GatewayUnavailable, render_connection_required
from tools.connectors.gateway.names import parse_connector_name
from tools.connectors.gateway.wire import execute_error_family
from tools.connectors.turn import connection_surface

__all__ = [
    "CONFIRMED",
    "FAILED",
    "NOT_SENT",
    "UNKNOWN",
    "Partition",
    "PlannedCall",
    "assemble_results",
    "fill_remote_failure",
    "partition_calls",
    "raised_outcome",
    "render_remote_entry",
    "splice_remote_results",
]

# Codes the user resolves by connecting the app; both carry the card or link.
_CONNECTION_CODES = frozenset({"CONNECTION_REQUIRED", "CONNECTION_EXPIRED"})

# Where a failed call stopped. NOT_SENT: refused before the app was asked, nothing changed.
# FAILED: the app answered with an error. UNKNOWN: no answer, the app may have done it.
# CONFIRMED: the app did it and only a local step after it (saving a download) failed.
NOT_SENT = "not_sent"
FAILED = "failed"
UNKNOWN = "unknown"
CONFIRMED = "confirmed"

# Gateway codes the family alone would misplace; any other product code is NOT_SENT, any other backend code
# UNKNOWN. A failure Hermes raises itself is stamped where it happens: one file code can come before or after
# the app ran (``files.execute_with_files``).
_OUTCOME_BY_CODE = {
    "PROVIDER_ERROR": FAILED,
    "PROVIDER_RATE_LIMITED": NOT_SENT,
    "POLICY_UNAVAILABLE": NOT_SENT,
}

_GUIDANCE = {
    UNKNOWN: ("No answer came back, so this call may already have run. If it changes data, do not repeat it: "
              "read the target back first to see whether it took effect."),
    CONFIRMED: "The call already ran in the app; only saving its output here failed. Do not repeat the call.",
}


def call_outcome(code: str, family: Optional[str] = None) -> str:
    """Where a call that ended in ``code`` stopped."""
    known = _OUTCOME_BY_CODE.get(code)
    if known:
        return known
    return NOT_SENT if execute_error_family(code, family) == "product" else UNKNOWN


def raised_outcome(exc: Exception) -> str:
    """Where a call stopped when its request raised. A request the gateway refused (or that never left)
    changed nothing; one with no answer may have. A refusal that followed an unanswered attempt keeps
    that attempt's uncertainty."""
    if outcome := getattr(exc, "outcome", None):
        return outcome
    if isinstance(exc, (GatewayAuthError, GatewayUnavailable)):
        return NOT_SENT
    status = getattr(exc, "status", None)
    return NOT_SENT if isinstance(status, int) and 400 <= status < 500 else UNKNOWN


def _with_outcome(payload: dict[str, Any], outcome: str) -> dict[str, Any]:
    """Beside the gateway's own ``hint``, which says how to fix the call, never in place of it."""
    payload["outcome"] = outcome
    guidance = _GUIDANCE.get(outcome)
    if guidance:
        payload["next_step"] = guidance
    return payload


@dataclass(frozen=True)
class PlannedCall:

    position: int
    name: str
    connector: str
    tool: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Partition:

    local: tuple[tuple[int, Mapping[str, Any]], ...]
    # Gateway request and response slots preserve this order.
    remote: tuple[PlannedCall, ...]
    errors: tuple[dict[str, Any], ...]


def partition_calls(calls: Sequence[Any]) -> Partition:
    """Treat malformed input as per-entry errors so sibling calls still run."""
    local: list[tuple[int, Mapping[str, Any]]] = []
    remote: list[PlannedCall] = []
    errors: list[dict[str, Any]] = []
    for position, call in enumerate(_as_sequence(calls)):
        name = call.get("name") if isinstance(call, Mapping) else None
        parsed = parse_connector_name(name)
        if parsed is not None:
            arguments = call.get("arguments")
            remote.append(
                PlannedCall(
                    position=position,
                    name=parsed.raw,
                    connector=parsed.connector,
                    tool=parsed.tool,
                    arguments=dict(arguments) if isinstance(arguments, Mapping) else {},
                )
            )
            continue
        if isinstance(name, str) and name.startswith("connectors__"):
            errors.append(
                _error_entry(
                    position,
                    name,
                    code="TOOL_NOT_FOUND",
                    message=(
                        "Malformed connector tool name; expected "
                        "connectors__<connector>__{tool}."
                    ),
                    outcome=NOT_SENT,
                )
            )
            continue
        local.append((position, call if isinstance(call, Mapping) else {}))
    return Partition(local=tuple(local), remote=tuple(remote), errors=tuple(errors))


def render_remote_entry(planned: PlannedCall, remote: Mapping[str, Any]) -> dict[str, Any]:
    """Use the shared connection shape so links render consistently.

    The model sees code, message, connector, hint, structured details, ``family`` when the gateway
    classified the failure, and the ``outcome``: one Hermes stamped itself, else the one its code implies.
    Transport details (status, request id) stay in the logs."""
    error = remote.get("error") if isinstance(remote, Mapping) else None
    account = _opt_str(remote.get("account")) if isinstance(remote, Mapping) else None
    if not isinstance(error, Mapping):
        data = remote.get("data") if isinstance(remote, Mapping) else None
        entry = _with_account({"index": planned.position, "name": planned.name, "response": data}, account)
        # Message metadata, never model content: dispatch lifts it off before the result is rendered.
        if isinstance(remote, Mapping) and remote.get("data_use"):
            entry["data_use"] = list(remote["data_use"])
        return entry

    code = str(error.get("code") or "PROVIDER_ERROR")
    message = str(error.get("message") or "The gateway reported an error.")
    if code in _CONNECTION_CODES:
        payload = render_connection_required(
            connector=_opt_str(error.get("connector")) or planned.connector,
            message=message,
            connect_url=_opt_str(error.get("connect_url")),
            hint=_opt_str(error.get("hint")),
            surface=connection_surface(),
            code=code,
        )
        # The account the link repairs or waits on; with no connect_url the user already holds its link.
        connection_id = _opt_str(error.get("connection_id"))
        if connection_id:
            payload["connection_id"] = connection_id
    else:
        payload = {"code": code, "message": message}
        connector = _opt_str(error.get("connector"))
        if connector:
            payload["connector"] = connector
        hint = _opt_str(error.get("hint"))
        if hint:
            payload["hint"] = hint
        details = error.get("details")
        if isinstance(details, Mapping) and details:
            payload["details"] = dict(details)
    family = _opt_str(error.get("family"))
    if family:
        payload["family"] = family
    _with_outcome(payload, _opt_str(error.get("outcome")) or call_outcome(code, family))
    return _with_account({"index": planned.position, "name": planned.name, "error": payload}, account)


def _with_account(entry: dict[str, Any], account: Optional[str]) -> dict[str, Any]:
    if account:
        entry["account"] = account
    return entry


def splice_remote_results(
    planned: Sequence[PlannedCall],
    remote_results: Optional[Sequence[Any]],
) -> list[dict[str, Any]]:
    """Correlate results by request slot; missing slots become per-entry errors."""
    results = _as_sequence(remote_results)
    entries: list[dict[str, Any]] = []
    for slot, plan in enumerate(_as_sequence(planned)):
        if slot < len(results) and isinstance(results[slot], Mapping):
            entries.append(render_remote_entry(plan, results[slot]))
        else:
            entries.append(
                _error_entry(
                    plan.position,
                    plan.name,
                    code="PROVIDER_ERROR",
                    message="The gateway returned no result for this call.",
                    outcome=UNKNOWN,
                )
            )
    return entries


def fill_remote_failure(
    planned: Sequence[PlannedCall],
    message: str,
    *,
    outcome: str,
    code: str = "PROVIDER_ERROR",
) -> list[dict[str, Any]]:
    return [
        _error_entry(plan.position, plan.name, code=code, message=message, outcome=outcome)
        for plan in planned
    ]


def assemble_results(
    total: int,
    *entry_groups: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Preserve call order and fill unclaimed slots with per-entry errors."""
    try:
        slot_count = max(0, int(total))
    except (TypeError, ValueError):
        slot_count = 0
    slots: list[Optional[dict[str, Any]]] = [None] * slot_count
    for group in entry_groups:
        for entry in _as_sequence(group):
            if not isinstance(entry, Mapping):
                continue
            index = entry.get("index")
            if isinstance(index, int) and 0 <= index < len(slots) and slots[index] is None:
                slots[index] = dict(entry)
    merged: list[dict[str, Any]] = []
    for position, entry in enumerate(slots):
        if entry is None:
            entry = _error_entry(
                position,
                "",
                code="PROVIDER_ERROR",
                message="No result was produced for this call.",
                outcome=UNKNOWN,
            )
        merged.append(entry)
    error_count = sum(1 for entry in merged if "error" in entry)
    return {
        "results": merged,
        "success_count": len(merged) - error_count,
        "error_count": error_count,
        "total_count": len(merged),
    }


def _error_entry(position: int, name: str, *, code: str, message: str, outcome: str) -> dict[str, Any]:
    return {
        "index": position,
        "name": name,
        "error": _with_outcome({"code": code, "message": message}, outcome),
    }


def _as_sequence(value: Any) -> Sequence[Any]:
    """Reject strings so malformed calls do not become character entries."""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return value
    return ()


def _opt_str(value: Any) -> Optional[str]:
    if isinstance(value, str) and value:
        return value
    return None
