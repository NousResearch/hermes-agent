from __future__ import annotations

import functools
import logging
from dataclasses import dataclass, field, replace as dataclass_replace
from typing import Any, Callable, Optional, Sequence

from tools.connectors import account_pin
from tools.connectors.gateway import client as gateway_client
from tools.connectors.gateway.config import connectors_available, guest_identity_pending
from tools.connectors.gateway.errors import GatewayAuthError, GatewayUnavailable, ToolGatewayError
from tools.connectors.gateway.files import execute_with_files, model_parameters
from tools.connectors.gateway.merge import fill_remote_failure, splice_remote_results
from tools.connectors.gateway.names import parse_connector_name, vendor_slug_candidates
from tools.managed_gateway_identity import CallRef

logger = logging.getLogger(__name__)

SIGN_IN_EXPIRED = "sign_in_expired"
UNREACHABLE = "unreachable"
# No Nous identity yet: the first hosted manage_connections action creates one.
NOT_SET_UP = "not_set_up"
NOT_SET_UP_MESSAGE = ("Hosted connectors are not set up for this user yet. "
                      "Call manage_connections to connect the app first; that sets them up.")

__all__ = [
    "NOT_SET_UP",
    "NOT_SET_UP_MESSAGE",
    "SIGN_IN_EXPIRED",
    "UNREACHABLE",
    "ConnectorLeg",
    "connector_describe",
    "connector_search_hits",
    "run_remote",
]


@dataclass(frozen=True)
class ConnectorLeg:
    payload: dict[str, Any] = field(default_factory=dict)
    failure: Optional[str] = None


_TOKEN_REJECTED_CODES = frozenset({"UNAUTHORIZED", "INVALID_TOKEN", "TOKEN_EXPIRED"})


def _leg_failure(exc: Exception) -> Optional[str]:
    if not isinstance(exc, GatewayAuthError):
        return UNREACHABLE
    if exc.code == NOT_SET_UP:
        return NOT_SET_UP
    if exc.status == 401 or str(exc.code).upper() in _TOKEN_REJECTED_CODES:
        return SIGN_IN_EXPIRED
    return None


def _default_client_factory(call: Optional[CallRef] = None):
    """The real client for the model's read and execute legs. These never create an identity."""
    if guest_identity_pending():
        raise GatewayAuthError(NOT_SET_UP_MESSAGE, code=NOT_SET_UP)
    return gateway_client.ConnectorClient(call=call)


def connector_search_hits(
    queries: Sequence[dict[str, Any]],
    *,
    availability: Optional[Callable[[], bool]] = None,
    client_factory: Optional[Callable[[], Any]] = None,
    call: Optional[CallRef] = None,
) -> ConnectorLeg:
    try:
        available = (availability or connectors_available)()
        if not available or not queries:
            return ConnectorLeg()
        client = client_factory() if client_factory else _default_client_factory(call)
        return ConnectorLeg(payload=client.search(list(queries)) or {})
    except GatewayUnavailable:
        logger.debug("Connector search skipped: gateway dark")
        return ConnectorLeg()
    except Exception as exc:  # the search leg degrades to a failure marker, never a crashed turn
        logger.warning("Connector search failed (D32): %s", exc, exc_info=True)
        return ConnectorLeg(failure=_leg_failure(exc))


def connector_describe(
    names: Sequence[str],
    *,
    availability: Optional[Callable[[], bool]] = None,
    client_factory: Optional[Callable[[], Any]] = None,
    call: Optional[CallRef] = None,
) -> ConnectorLeg:
    try:
        available = (availability or connectors_available)()
        if not available:
            return ConnectorLeg()
        # Resolve each name independently: candidates can overlap across composed names.
        wanted = {parsed.raw: vendor_slug_candidates(parsed.connector, parsed.tool)
                  for parsed in map(parse_connector_name, names) if parsed is not None}
        if not wanted:
            return ConnectorLeg()
        client = client_factory() if client_factory else _default_client_factory(call)
        schemas = client.schemas(list(dict.fromkeys(slug for slugs in wanted.values() for slug in slugs)))["schemas"]
        tools: dict[str, Any] = {}
        for composed, candidates in wanted.items():
            schema = next((schemas[slug] for slug in candidates if slug in schemas), None)
            if schema is None:
                continue
            tools[composed] = {
                "description": str(schema.get("description") or ""),
                "parameters": model_parameters(composed, schema.get("input_schema") or {}, schema.get("file_downloadable"),
                                               call.task_id if call else None),
            }
        return ConnectorLeg(payload={"tools": tools})
    except GatewayUnavailable:
        logger.debug("Connector describe skipped: gateway dark")
        return ConnectorLeg()
    except Exception as exc:  # the describe leg degrades to a failure marker, never a crashed turn
        logger.warning("Connector describe failed (D32): %s", exc, exc_info=True)
        return ConnectorLeg(failure=_leg_failure(exc))


def run_remote(
    planned,
    dispatch_id: Optional[str],
    *,
    availability: Optional[Callable[[], bool]],
    client_factory: Optional[Callable[[], Any]],
    turn_id: Optional[str] = None,
    task_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    try:
        available = (availability or connectors_available)()
    except Exception:  # an availability probe that fails is a closed gate
        logger.debug("Connector availability check failed; treating connectors as unavailable", exc_info=True)
        available = False
    if not available:
        return fill_remote_failure(
            planned,
            "Unknown tool: connectors are not available in this session.",
            code="TOOL_NOT_FOUND",
        )

    # An app the user pinned to one account with ``@app:`` runs under that account or not at all.
    # Checked here, after every hook and middleware could have rewritten the arguments.
    checked = [account_pin.check_call(plan, session_id) for plan in planned]
    refused = {slot: entry for slot, (_, entry) in enumerate(checked) if entry is not None}
    if refused:
        allowed = [slot for slot in range(len(planned)) if slot not in refused]
        ran = iter(run_remote([checked[slot][0] for slot in allowed], dispatch_id, availability=lambda: True,
                              client_factory=client_factory, turn_id=turn_id, task_id=task_id,
                              session_id=session_id) if allowed else [])
        return [refused[slot] if slot in refused else next(ran) for slot in range(len(planned))]
    planned = [plan for plan, _ in checked]
    # Try the conventional prefix first; only confirmed misses get a literal retry.
    sent = [dataclass_replace(plan, tool=vendor_slug_candidates(plan.connector, plan.tool)[0]) for plan in planned]
    connect = functools.cache(client_factory or functools.partial(
        _default_client_factory, CallRef(turn_id=turn_id, tool_call_id=dispatch_id)))
    entries = _execute(connect, sent, task_id, dispatch_id)
    misses = [slot for slot, entry in enumerate(entries) if entry.get("error", {}).get("code") == "TOOL_NOT_FOUND"]
    if misses:
        for slot, entry in zip(misses, _execute(connect, [planned[slot] for slot in misses], task_id, dispatch_id)):
            entries[slot] = entry
    return entries


def _execute(connect: Callable[[], Any], planned: list, task_id: Optional[str],
             dispatch_id: Optional[str]) -> list[dict[str, Any]]:
    try:
        return splice_remote_results(planned, execute_with_files(connect(), planned, task_id))
    except ToolGatewayError as exc:
        logger.warning("Connector execute for dispatch %s failed (%s): %s", dispatch_id, exc.code, exc)
        return fill_remote_failure(planned, f"The connector gateway request failed: {exc}")
    except Exception:
        logger.exception("Connector execute for dispatch %s failed unexpectedly", dispatch_id)
        return fill_remote_failure(planned, "The connector gateway request failed unexpectedly.")
