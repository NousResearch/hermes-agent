from __future__ import annotations

import functools
import logging
from dataclasses import dataclass, field, replace as dataclass_replace
from typing import Any, Callable, Optional, Sequence

from tools.connectors.gateway.config import connectors_available, guest_identity_pending
from tools.connectors.gateway.errors import (
    REPLAY_STOPPED_CODE,
    REPLAY_STOPPED_HINT,
    REPLAY_STOPPED_MESSAGE,
    GatewayAuthError,
    GatewayUnavailable,
    SendRefused,
    ToolGatewayError,
    proven_unanswered,
)
from tools.connectors.gateway.files import execute_with_files, model_parameters
from tools.connectors.gateway.merge import fill_remote_failure, splice_remote_results
from tools.connectors.gateway.names import parse_connector_name, vendor_slug_candidates
from tools.managed_gateway_identity import CallRef

logger = logging.getLogger(__name__)

# The codes of an entry the execute guard refused: nothing it sent this time reported an account.
_REFUSED_CODES = frozenset({"APPROVAL_CHANGED", REPLAY_STOPPED_CODE})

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
    before_send: Optional[Callable[[], Optional[str]]] = None,
    observe: Optional[Callable[[dict[str, Any]], None]] = None,
) -> list[dict[str, Any]]:
    """``before_send`` runs before every execute transmission of each attempt (the literal-name retry
    included); a refusal it returns sends that request nothing (:class:`SendRefused`).

    ``observe`` gets each answered miss that reported an account before its literal retry is staged,
    so the caller records it first: the retry's ``before_send`` then sees an account the miss revealed,
    and a retry that is refused or unanswered leaves that record (or a newer one) in place."""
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
    sent = [dataclass_replace(plan, tool=vendor_slug_candidates(plan.connector, plan.tool)[0]) for plan in planned]
    connect = functools.cache(client_factory or functools.partial(
        _default_client_factory, CallRef(turn_id=turn_id, tool_call_id=dispatch_id)))
    entries = _execute(connect, sent, task_id, dispatch_id, before_send)
    misses = [slot for slot, entry in enumerate(entries) if entry.get("error", {}).get("code") == "TOOL_NOT_FOUND"]
    if misses:
        if observe is not None:
            for slot in misses:
                if entries[slot].get("account"):
                    observe(entries[slot])
        retry = [planned[slot] for slot in misses]
        for slot, entry in zip(misses, _execute(connect, retry, task_id, dispatch_id, before_send)):
            entries[slot] = _after_miss(entries[slot], entry)
    return entries


def _after_miss(miss: dict[str, Any], retry: dict[str, Any]) -> dict[str, Any]:
    """The retry's entry, keeping what its answered *miss* said about the account. An unanswered retry
    (not a refused one) of a miss that reported no account is an answered request with no account,
    so it is not ``account_unreported``; a miss that reported one was already observed."""
    unanswered = retry.get("account_unreported") and retry.get("error", {}).get("code") not in _REFUSED_CODES
    if unanswered and not miss.get("account"):
        retry = {key: value for key, value in retry.items() if key != "account_unreported"}
    return retry


def _execute(connect: Callable[[], Any], planned: list, task_id: Optional[str], dispatch_id: Optional[str],
             before_send: Optional[Callable[[], Optional[str]]] = None) -> list[dict[str, Any]]:
    try:
        return splice_remote_results(planned, execute_with_files(connect(), planned, task_id, before_send=before_send))
    except SendRefused as exc:
        # The refused transmission never left the client and nothing this request received names an
        # account, so the newer record the guard refused on stands (``account_unreported``). A refused
        # first send never ran; a refused resend after a transmission with an unknown outcome stopped
        # only the replay, so it must not read as "never ran".
        replay = exc.after_uncertain_send
        entries = fill_remote_failure(planned, REPLAY_STOPPED_MESSAGE if replay else str(exc),
                                      code=REPLAY_STOPPED_CODE if replay else "APPROVAL_CHANGED")
        for entry in entries:
            if replay:
                entry["error"]["hint"] = REPLAY_STOPPED_HINT
            entry["account_unreported"] = True
        return entries
    except ToolGatewayError as exc:
        logger.warning("Connector execute for dispatch %s failed (%s): %s", dispatch_id, exc.code, exc)
        entries = fill_remote_failure(planned, f"The connector gateway request failed: {exc}")
        # Only a request no attempt of which got an HTTP response says nothing about the account; an
        # auth refusal or any answered error stays an unknown-account result.
        if proven_unanswered(exc):
            for entry in entries:
                entry["account_unreported"] = True
        return entries
    except Exception:
        logger.exception("Connector execute for dispatch %s failed unexpectedly", dispatch_id)
        return fill_remote_failure(planned, "The connector gateway request failed unexpectedly.")
