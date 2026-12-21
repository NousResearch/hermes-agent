from __future__ import annotations

import functools
import logging
from dataclasses import dataclass, field, replace as dataclass_replace
from typing import Any, Callable, Optional, Sequence

from awareness.sender_checks import label_entry
from tools.connectors.gateway.config import connectors_available, guest_identity_pending
from tools.connectors.gateway.errors import (
    FALLBACK_WITHHELD_MESSAGE,
    REPLAY_STOPPED_CODE,
    REPLAY_STOPPED_HINT,
    REPLAY_STOPPED_MESSAGE,
    NOT_SET_UP,
    GatewayAuthError,
    GatewayUnavailable,
    SendRefused,
    ToolGatewayError,
    carries_gateway_answer,
    refuse_fresh_request,
)
from tools.connectors.gateway.files import execute_with_files, model_parameters
from tools.connectors.gateway.merge import (
    REFUSED_SEND,
    UNANSWERED_SEND,
    CallTrace,
    fill_remote_failure,
    settle,
    splice_remote_results,
)
from tools.connectors.gateway.names import parse_connector_name, vendor_slug_candidates
from tools.managed_gateway_identity import CallRef

logger = logging.getLogger(__name__)

SIGN_IN_EXPIRED = "sign_in_expired"
UNREACHABLE = "unreachable"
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
    report_refusal: Optional[Callable[[Any], Optional[str]]] = None,
) -> list[dict[str, Any]]:
    """``before_send`` runs before every execute transmission of each attempt (the literal-name retry
    included); a refusal it returns sends that request nothing (:class:`SendRefused`).

    ``observe`` gets each answered miss that reported an account before its literal retry is staged,
    so the caller records it first: the retry's ``before_send`` then sees an account the miss revealed,
    and a retry that is refused or unanswered leaves that record (or a newer one) in place.

    ``report_refusal`` checks each miss's own reported account against the approval before its retry
    is prepared, independently of the shared record a newer dispatch may hold (:func:`_retry_refusal`).

    The literal retry is a fresh-key request, so a miss whose request may already have run the call
    (an earlier transmission was cut off or answered 5xx) gets none (:func:`refuse_fresh_request`); it
    reports the outcome as unknown instead. Only a retry a plain miss licensed starts fresh evidence.
    Each call's :class:`~tools.connectors.gateway.merge.CallTrace` records what its request proved;
    every entry leaves through :func:`~tools.connectors.gateway.merge.settle`, so a failure (returned
    or raised) after a transmission that may have run the call never asks for it again."""
    try:
        available = (availability or connectors_available)()
    except Exception:
        available = False
    if not available:
        # Refused here before any request: says nothing about the account (no ``observe``, no retry).
        unavailable = fill_remote_failure(planned, "Unknown tool: connectors are not available in this session.",
                                          code="TOOL_NOT_FOUND")
        return [settle(entry, CallTrace(account_unreported=UNANSWERED_SEND)) for entry in unavailable]

    # Try the conventional prefix first; only confirmed misses get a literal retry.
    sent = [dataclass_replace(plan, tool=vendor_slug_candidates(plan.connector, plan.tool)[0]) for plan in planned]
    connect = functools.cache(client_factory or functools.partial(
        _default_client_factory, CallRef(turn_id=turn_id, tool_call_id=dispatch_id)))
    entries, traces = _execute(connect, sent, task_id, dispatch_id, before_send)
    misses = [slot for slot, entry in enumerate(entries) if entry.get("error", {}).get("code") == "TOOL_NOT_FOUND"]
    if misses:
        if observe is not None:
            for slot in misses:
                if entries[slot].get("account"):
                    observe(entries[slot])
        retried = []
        for slot in misses:
            try:
                if refusal := _retry_refusal(entries[slot], before_send, report_refusal):
                    raise SendRefused(refusal, after_uncertain_send=traces[slot].may_have_run)
                refuse_fresh_request(before_send, earlier_may_have_run=traces[slot].may_have_run)
            except SendRefused as exc:
                (entries[slot],), (traces[slot],) = _refused(planned[slot:slot + 1], exc,
                                                             reported=bool(entries[slot].get("account")))
                continue
            retried.append(slot)
        if retried:
            retry = [planned[slot] for slot in retried]
            for slot, entry, trace in zip(retried, *_execute(connect, retry, task_id, dispatch_id, before_send)):
                entries[slot], traces[slot] = entry, _after_miss(entries[slot], trace)
    return [label_entry(plan, settle(entry, trace)) for plan, entry, trace in zip(planned, entries, traces)]


def gateway_auth_code(exc: GatewayAuthError) -> str:
    """The one sign-in vs access rule for a gateway auth rejection (tools listing and execute alike):
    SIGN_IN_EXPIRED / NOT_SET_UP when the profile's Portal sign-in itself failed, else the wire's 403
    code TOOL_NOT_ALLOWED (an entitlement or policy refusal such as FORBIDDEN), which no retry fixes."""
    return _AUTH_ENTRY_CODES.get(_leg_failure(exc), "TOOL_NOT_ALLOWED")


def _execute_failure_code(exc: ToolGatewayError) -> str:
    """Never PROVIDER_ERROR for an auth rejection: callers read that as a passing outage."""
    return gateway_auth_code(exc) if isinstance(exc, GatewayAuthError) else "PROVIDER_ERROR"


def _retry_refusal(miss: dict[str, Any], before_send: Optional[Callable[[], Optional[str]]],
                   report_refusal: Optional[Callable[[Any], Optional[str]]]) -> Optional[str]:
    """Why the literal retry of an answered *miss* may not start, checked before it is staged or sent:
    the miss itself reported another account than the approval named (the shared record may still name
    the approved one, held there by a newer dispatch's report), or the shared record changed. The
    retry's own ``before_send`` still guards each of its transmissions."""
    if report_refusal is not None and (refusal := report_refusal(miss.get("account"))):
        return refusal
    return before_send() if before_send is not None else None


def _after_miss(miss: dict[str, Any], retry: CallTrace) -> CallTrace:
    """The retry's trace, keeping what its answered *miss* said about the account. A retry no answer
    spoke for (unanswered, or refused on this computer; not one the guard refused on a newer record) of
    a miss that reported no account is an answered request with no account, so it is not
    account-unreported and drops the record; a miss that reported one was already observed."""
    if retry.account_unreported == UNANSWERED_SEND and not miss.get("account"):
        retry.account_unreported = None
    return retry


def _refused(planned: list, exc: SendRefused, *, reported: bool = False,
             ) -> tuple[list[dict[str, Any]], list[CallTrace]]:
    """The refused transmission never left the client. A refused first send never ran. After a
    transmission with an unknown outcome only the replay or fallback was stopped, so it must not read
    as "never ran", nor blame an account that is unchanged. The message is Hermes's own and already
    safe, so its trace is fresh: :func:`settle` keeps it.

    The account axis: a guard refusal (a first send, or a replay stopped because the record changed)
    leaves the record the guard checked, or the newer one it refused on, in place (REFUSED_SEND). A
    fallback withheld with the account unchanged always follows an answer (the miss or rejected form
    that invited it): like every answered failure naming no account it drops the record, unless that
    answer reported the account (*reported*: the miss was already observed, so its record stands)."""
    if exc.after_uncertain_send:
        message = REPLAY_STOPPED_MESSAGE if exc.account_changed else FALLBACK_WITHHELD_MESSAGE
        entries = fill_remote_failure(planned, message, code=REPLAY_STOPPED_CODE)
    else:
        entries = fill_remote_failure(planned, str(exc), code="APPROVAL_CHANGED")
    for entry in entries:
        if exc.after_uncertain_send:
            entry["error"]["hint"] = REPLAY_STOPPED_HINT
    withheld_unreported = exc.after_uncertain_send and not exc.account_changed and not reported
    return entries, [CallTrace(account_unreported=None if withheld_unreported else REFUSED_SEND) for _ in planned]


def _execute(connect: Callable[[], Any], planned: list, task_id: Optional[str], dispatch_id: Optional[str],
             before_send: Optional[Callable[[], Optional[str]]] = None,
             ) -> tuple[list[dict[str, Any]], list[CallTrace]]:
    """One request's entries and their traces. A raised failure fills every call; the client has
    already written whether an earlier transmission may have run it into each trace it was given."""
    traces = [CallTrace() for _ in planned]
    try:
        results = execute_with_files(connect(), planned, task_id, before_send=before_send, traces=traces)
        return splice_remote_results(planned, results), traces
    except SendRefused as exc:
        return _refused(planned, exc)
    except ToolGatewayError as exc:
        logger.warning("Connector execute for dispatch %s failed (%s): %s", dispatch_id, exc.code, exc)
        entries = fill_remote_failure(planned, f"The connector gateway request failed: {exc}",
                                      code=_execute_failure_code(exc))
        for entry, trace in zip(entries, traces):
            # Only a failure carrying no gateway answer (no attempt got an HTTP response, or Hermes refused it
            # here first: no origin, no Nous identity yet) says nothing about the account, unless the call's
            # staging was answered first; an auth refusal or any answered error stays an unknown-account result.
            answered = carries_gateway_answer(exc) or trace.staging_answered
            trace.account_unreported = None if answered else UNANSWERED_SEND
            if trace.may_have_run:  # quote the request's own code, as a returned failure does
                entry["error"]["code"] = exc.code
        return entries, traces
    except Exception:
        logger.exception("Connector execute for dispatch %s failed unexpectedly", dispatch_id)
        for trace in traces:
            trace.account_unreported = None
        return fill_remote_failure(planned, "The connector gateway request failed unexpectedly."), traces
