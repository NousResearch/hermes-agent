from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace as dataclass_replace
from typing import Any, Callable, Optional, Sequence

from tools.connectors.gateway.config import connectors_available, guest_identity_pending
from tools.connectors.gateway.errors import GatewayAuthError, GatewayUnavailable, ToolGatewayError
from tools.connectors.gateway.files import FileInputError, model_parameters, save_outputs, stage_inputs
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
# The entry code of an execute that failed on the sign-in itself, so a caller can tell it from an outage.
_AUTH_ENTRY_CODES = {SIGN_IN_EXPIRED: "SIGN_IN_EXPIRED", NOT_SET_UP: "NOT_SET_UP"}


def _leg_failure(exc: Exception) -> Optional[str]:
    if isinstance(exc, GatewayAuthError) and exc.code == NOT_SET_UP:
        return NOT_SET_UP
    if isinstance(exc, GatewayAuthError):
        if exc.status == 401 or str(exc.code).upper() in _TOKEN_REJECTED_CODES:
            return SIGN_IN_EXPIRED
        return None
    return UNREACHABLE


def _default_client_factory(call: Optional[CallRef] = None):
    """The real client for the model's read and execute legs. These never create an identity."""
    from tools.connectors.gateway.client import ConnectorClient

    if guest_identity_pending():
        raise GatewayAuthError(NOT_SET_UP_MESSAGE, code=NOT_SET_UP)
    return ConnectorClient(call=call)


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
    except Exception as exc:
        logger.warning("Connector search failed (D32): %s", exc)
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
        wanted: dict[str, tuple[str, ...]] = {}
        request_slugs: list[str] = []
        for name in names:
            parsed = parse_connector_name(name)
            if parsed is None or parsed.raw in wanted:
                continue
            candidates = vendor_slug_candidates(parsed.connector, parsed.tool)
            wanted[parsed.raw] = candidates
            for slug in candidates:
                if slug not in request_slugs:
                    request_slugs.append(slug)
        if not wanted:
            return ConnectorLeg()
        client = client_factory() if client_factory else _default_client_factory(call)
        response = client.schemas(request_slugs) or {}
        raw_schemas = response.get("schemas")
        schemas: dict[str, Any] = raw_schemas if isinstance(raw_schemas, dict) else {}
        tools: dict[str, Any] = {}
        for composed, candidates in wanted.items():
            schema = next(
                (schemas[slug] for slug in candidates
                 if isinstance(schemas.get(slug), dict)),
                None,
            )
            if schema is None:
                continue
            tools[composed] = {
                "description": str(schema.get("description") or ""),
                "parameters": model_parameters(composed, schema.get("input_schema") or {}),
            }
        return ConnectorLeg(payload={"tools": tools})
    except GatewayUnavailable:
        logger.debug("Connector describe skipped: gateway dark")
        return ConnectorLeg()
    except Exception as exc:
        logger.warning("Connector describe failed (D32): %s", exc)
        return ConnectorLeg(failure=_leg_failure(exc))


def run_remote(
    planned,
    dispatch_id: Optional[str],
    *,
    availability: Optional[Callable[[], bool]],
    client_factory: Optional[Callable[[], Any]],
    turn_id: Optional[str] = None,
    task_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """One entry per planned call. Every hosted read passes here (one call, a ``tool_call`` batch's
    entries, code-execution helpers), so each mail entry of a watched account gets its sender check
    and rule here (``awareness.sender_checks.label_entry``)."""
    from awareness.sender_checks import label_entry

    entries = _run_remote(planned, dispatch_id, availability=availability, client_factory=client_factory,
                          turn_id=turn_id, task_id=task_id)
    return [label_entry(plan, entry) for plan, entry in zip(planned, entries)]


def _run_remote(
    planned,
    dispatch_id: Optional[str],
    *,
    availability: Optional[Callable[[], bool]],
    client_factory: Optional[Callable[[], Any]],
    turn_id: Optional[str] = None,
    task_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    try:
        available = (availability or connectors_available)()
    except Exception:
        available = False
    if not available:
        return fill_remote_failure(
            planned,
            "Unknown tool: connectors are not available in this session.",
            code="TOOL_NOT_FOUND",
        )

    # Try the conventional prefix first; only confirmed misses get a literal retry.
    wire_planned = [
        dataclass_replace(
            plan,
            tool=vendor_slug_candidates(plan.connector, plan.tool)[0],
        )
        for plan in planned
    ]
    try:
        client = client_factory() if client_factory else _default_client_factory(
            CallRef(turn_id=turn_id, tool_call_id=dispatch_id))
        entries = splice_remote_results(planned, _execute_with_files(client, wire_planned, task_id))
    except ToolGatewayError as exc:
        logger.warning(
            "Connector execute for dispatch %s failed (%s): %s",
            dispatch_id,
            exc.code,
            exc,
        )
        return fill_remote_failure(
            planned, f"The connector gateway request failed: {exc}",
            code=_AUTH_ENTRY_CODES.get(_leg_failure(exc), "PROVIDER_ERROR"),
        )
    except Exception as exc:
        logger.warning(
            "Connector execute for dispatch %s failed unexpectedly: %s",
            dispatch_id,
            exc,
        )
        return fill_remote_failure(
            planned, "The connector gateway request failed unexpectedly."
        )

    fallback_slots: list[int] = []
    fallback_planned = []
    for slot, (plan, entry) in enumerate(zip(planned, entries)):
        primary, literal = vendor_slug_candidates(plan.connector, plan.tool)
        error = entry.get("error") if isinstance(entry, dict) else None
        if (
            primary != literal
            and isinstance(error, dict)
            and error.get("code") == "TOOL_NOT_FOUND"
        ):
            fallback_slots.append(slot)
            fallback_planned.append(dataclass_replace(plan, tool=literal))
    if not fallback_planned:
        return entries

    # Retry confirmed misses once without disturbing successful sibling slots.
    try:
        fallback_entries = splice_remote_results(
            fallback_planned, _execute_with_files(client, fallback_planned, task_id))
    except ToolGatewayError as exc:
        logger.warning(
            "Connector execute fallback for dispatch %s failed (%s): %s",
            dispatch_id,
            exc.code,
            exc,
        )
        fallback_entries = fill_remote_failure(
            fallback_planned, f"The connector gateway request failed: {exc}",
            code=_AUTH_ENTRY_CODES.get(_leg_failure(exc), "PROVIDER_ERROR"),
        )
    except Exception as exc:
        logger.warning(
            "Connector execute fallback for dispatch %s failed unexpectedly: %s",
            dispatch_id,
            exc,
        )
        fallback_entries = fill_remote_failure(
            fallback_planned, "The connector gateway request failed unexpectedly."
        )
    for slot, fallback_entry in zip(fallback_slots, fallback_entries):
        entries[slot] = fallback_entry
    return entries



def _execute_with_files(client: Any, planned: Sequence[Any], task_id: Optional[str]) -> list[Optional[dict[str, Any]]]:
    """Execute ``planned`` with every file input staged first and every returned file saved.

    A call whose file input is refused or fails to stage gets that error as its result and is never
    executed; its siblings still run."""
    from tools.connectors.gateway.client import return_to_args

    results: list[Optional[dict[str, Any]]] = [None] * len(planned)
    runnable: list[tuple[int, Any]] = []
    for slot, plan in enumerate(planned):
        try:
            runnable.append((slot, stage_inputs(client, plan, task_id=task_id)))
        except FileInputError as exc:
            logger.warning("Connector %s file input refused (%s): %s", plan.name, exc.code, exc)
            results[slot] = exc.result()
    if runnable:
        # A CONNECTION_REQUIRED link minted by this call is the user's next click, so the call names
        # the surface that browser should come back to.
        remote = client.execute([plan for _, plan in runnable], **return_to_args())
        for (slot, _), result in zip(runnable, remote or ()):
            results[slot] = save_outputs(client, result)
    return results
