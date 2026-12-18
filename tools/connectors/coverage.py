"""Content-free coverage records for hosted connector calls: ``$HERMES_HOME/logs/connector-events.log``.

One JSON line per call joins who asked (conversation, turn, tool call), the account alias, the
action's facet, the policy decision, who made it, and the outcome, keyed by the gateway's request
id. Arguments, response data and credentials are never written. Fields the hosted side does not
report stay unknown: the gateway sends no policy revision per call and no provider confirmation,
so ``policy_revision`` is ``null`` and ``service_confirmation`` is ``"unknown"`` on every call
record. Each profile writes its own file, so the log never mixes agents.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Mapping, Optional, Sequence

from hermes_cli.dashboard_auth.audit import append_audit_line
from hermes_constants import get_hermes_home
from tools.managed_gateway_identity import CallRef, _conversation_id

logger = logging.getLogger(__name__)

__all__ = ["LOG_NAME", "record_call_outcomes", "record_policy_read"]

LOG_NAME = "connector-events.log"

# Only these codes name a policy decision; any other failure leaves the decision unknown.
_DENIED_BY = {"TOOL_NOT_ALLOWED": "gateway", "CONNECTOR_OFF_FOR_AGENT": "agent"}


def _write(event: str, fields: dict[str, Any]) -> None:
    try:
        append_audit_line(get_hermes_home() / "logs" / LOG_NAME, event, fields)
    except OSError as exc:  # a broken log must never fail the call it describes
        logger.warning("connector coverage log write failed: %s", exc)


def _call_fields(plan: Any, result: Any, call: Optional[CallRef], facet: Callable[[str, str], str]) -> dict[str, Any]:
    error = result.get("error") if isinstance(result, Mapping) else None
    code = str(error.get("code") or "PROVIDER_ERROR") if isinstance(error, Mapping) else None
    if not isinstance(result, Mapping):
        decision, decided_by, outcome = "unknown", None, "NO_RESULT"
    elif code is None:
        # The gateway ran the call, so its policy let it through.
        decision, decided_by, outcome = "allowed", "gateway", "ok"
    elif code in _DENIED_BY:
        decision, decided_by, outcome = "denied", _DENIED_BY[code], code
    else:
        decision, decided_by, outcome = "unknown", None, code
    request_id = (error.get("request_id") if isinstance(error, Mapping) else None) or (
        result.get("request_id") if isinstance(result, Mapping) else None)
    return {
        "request_id": request_id,
        "dispatch": call.tool_call_id if call else None,
        "turn": call.turn_id if call else None,
        "session": _conversation_id(),
        "connector": plan.connector,
        "tool": plan.tool,
        "account": result.get("account") if isinstance(result, Mapping) else None,
        "action": facet(plan.connector, plan.tool),
        "policy_revision": None,
        "decision": decision,
        "decided_by": decided_by,
        "outcome": outcome,
        "service_confirmation": "unknown",
    }


def record_call_outcomes(planned: Sequence[Any], results: Optional[Sequence[Any]], call: Optional[CallRef],
                         facet: Callable[[str, str], str]) -> None:
    """One ``connector_call`` line per planned call, in request order. ``facet(connector, tool)`` names
    the action from a listing already on disk, or ``unknown``."""
    results = list(results or ())
    for slot, plan in enumerate(planned):
        _write("connector_call", _call_fields(plan, results[slot] if slot < len(results) else None, call, facet))


def record_policy_read(route: str, revision: str, mode: str, request_id: Optional[str]) -> None:
    """The effective policy revision the portal reported on a read or write of the policy."""
    _write("connector_policy", {"route": route, "policy_revision": revision, "mode": mode, "request_id": request_id})