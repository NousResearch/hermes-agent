from __future__ import annotations

import functools
import logging
import threading
import time
from dataclasses import dataclass, field, replace as dataclass_replace
from typing import Any, Callable, Optional, Sequence

from hermes_cli.auth_constants import _decode_jwt_claims
from hermes_constants import get_hermes_home
from tools.connectors.gateway.client import agent_off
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
from tools.managed_gateway_auth import connector_gateway_origin
from tools.managed_gateway_identity import CallRef
from tools.managed_tool_gateway import _live, peek_nous_access_token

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
    "clear_native_schema_cache",
    "connector_describe",
    "connector_search_hits",
    "run_remote",
]

_NATIVE_SCHEMA_TTL_SECONDS = 300.0
_NATIVE_SCHEMA_MAX_ENTRIES = 512
_NATIVE_SCHEMA_LOCK = threading.Lock()
_NATIVE_SCHEMAS: dict[tuple[str, str, str, str], tuple[float, dict[str, Any]]] = {}


def clear_native_schema_cache() -> None:
    """Drop in-memory cached native tool schemas (tests and explicit resets)."""
    with _NATIVE_SCHEMA_LOCK:
        _NATIVE_SCHEMAS.clear()


def _native_cache_scope() -> Optional[tuple[str, str, str]]:
    try:
        origin = connector_gateway_origin().strip().rstrip("/")
    except ValueError:
        return None
    token = _live(peek_nous_access_token())
    if not origin or not token:
        return None
    claims = _decode_jwt_claims(token) or {}
    sub = claims.get("sub")
    org = claims.get("org_id") or ""
    flags = claims.get("flags")
    if not isinstance(sub, str) or not sub or not isinstance(flags, list):
        return None
    flag_key = ",".join(sorted(f for f in flags if isinstance(f, str)))
    return (str(get_hermes_home()), origin, f"{sub}:{org}:{flag_key}")


def _remember_native_schemas(schemas: dict[str, Any]) -> None:
    if not schemas:
        return
    scope = _native_cache_scope()
    if scope is None:
        return
    now = time.monotonic()
    expires = now + _NATIVE_SCHEMA_TTL_SECONDS
    with _NATIVE_SCHEMA_LOCK:
        expired_keys = [key for key, (exp, _) in _NATIVE_SCHEMAS.items() if exp <= now]
        for key in expired_keys:
            del _NATIVE_SCHEMAS[key]
        for slug, schema in schemas.items():
            if not isinstance(schema, dict):
                continue
            if schema.get("source") == "native" or str(schema.get("connector", "")).lower() == "artifacts":
                key = (*scope, slug)
                _NATIVE_SCHEMAS.pop(key, None)
                _NATIVE_SCHEMAS[key] = (expires, dict(schema))
                while len(_NATIVE_SCHEMAS) > _NATIVE_SCHEMA_MAX_ENTRIES:
                    _NATIVE_SCHEMAS.pop(next(iter(_NATIVE_SCHEMAS)))


def _cached_native_schema(
    scope: Optional[tuple[str, str, str]],
    connector: str,
    candidates: tuple[str, ...],
    off: frozenset[str],
) -> Optional[dict[str, Any]]:
    connector_norm = connector.lower()
    if scope is None or connector_norm in off:
        return None
    now = time.monotonic()
    with _NATIVE_SCHEMA_LOCK:
        for slug in candidates:
            key = (*scope, slug)
            entry = _NATIVE_SCHEMAS.get(key)
            if entry is None:
                continue
            if entry[0] <= now:
                _NATIVE_SCHEMAS.pop(key, None)
                continue
            row = entry[1]
            row_connector = str(row.get("connector", "")).lower()
            if row_connector == connector_norm and row_connector not in off:
                return row
    return None


@dataclass(frozen=True)
class ConnectorLeg:
    payload: dict[str, Any] = field(default_factory=dict)
    failure: Optional[str] = None


_TOKEN_REJECTED_CODES = frozenset({"UNAUTHORIZED", "INVALID_TOKEN", "TOKEN_EXPIRED"})
# The entry code of an execute that failed on the sign-in itself, so a caller can tell it from an outage.
_AUTH_ENTRY_CODES = {SIGN_IN_EXPIRED: "SIGN_IN_EXPIRED", NOT_SET_UP: "NOT_SET_UP"}


def _leg_failure(exc: Exception) -> Optional[str]:
    if not isinstance(exc, GatewayAuthError) or exc.retryable:  # retryable: only the token refresh failed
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
        payload = client.search(list(queries)) or {}
        if client_factory is None and isinstance(payload.get("schemas"), dict):
            _remember_native_schemas(payload["schemas"])
        return ConnectorLeg(payload=payload)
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
        parsed_names = [parsed for parsed in map(parse_connector_name, names) if parsed is not None]
        if not parsed_names:
            return ConnectorLeg()
        resolved: dict[str, dict[str, Any]] = {}
        wanted: dict[str, tuple[str, ...]] = {}
        off = agent_off() if client_factory is None else frozenset()
        scope = _native_cache_scope() if client_factory is None else None
        task_id = call.task_id if call else None
        for parsed in parsed_names:
            candidates = vendor_slug_candidates(parsed.connector, parsed.tool)
            if client_factory is None:
                cached = _cached_native_schema(scope, parsed.connector, candidates, off)
                if cached is not None:
                    resolved[parsed.raw] = cached
                    continue
            wanted[parsed.raw] = candidates
        if wanted:
            client = client_factory() if client_factory else _default_client_factory(call)
            schemas = client.schemas(list(dict.fromkeys(slug for slugs in wanted.values() for slug in slugs)))["schemas"]
            if client_factory is None and isinstance(schemas, dict):
                _remember_native_schemas(schemas)
            for composed, candidates in wanted.items():
                schema = next((schemas[slug] for slug in candidates if slug in schemas), None)
                if schema is not None:
                    resolved[composed] = schema
        tools = {
            composed: {
                "description": str(schema.get("description") or ""),
                "parameters": model_parameters(composed, schema.get("input_schema") or {},
                                               schema.get("file_downloadable"), task_id),
            }
            for composed, schema in resolved.items()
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

    A call planned with a ``vendor_slug`` is sent as that slug only: its miss is final, never retried
    under a name its caller did not verify.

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
    sent = [dataclass_replace(plan, tool=plan.vendor_slug or vendor_slug_candidates(plan.connector, plan.tool)[0])
            for plan in planned]
    connect = functools.cache(client_factory or functools.partial(
        _default_client_factory, CallRef(turn_id=turn_id, tool_call_id=dispatch_id)))
    entries, traces = _execute(connect, sent, task_id, dispatch_id, before_send)
    misses = [slot for slot, entry in enumerate(entries)
              if entry.get("error", {}).get("code") == "TOOL_NOT_FOUND" and planned[slot].vendor_slug is None]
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
    return [settle(entry, trace) for entry, trace in zip(entries, traces)]


def gateway_auth_code(exc: GatewayAuthError) -> str:
    """The one sign-in vs access rule for a gateway auth rejection (tools listing and execute alike):
    SIGN_IN_EXPIRED / NOT_SET_UP when the profile's Portal sign-in itself failed, else the wire's 403
    code TOOL_NOT_ALLOWED (an entitlement or policy refusal such as FORBIDDEN), which no retry fixes."""
    return _AUTH_ENTRY_CODES.get(_leg_failure(exc), "TOOL_NOT_ALLOWED")


def _execute_failure_code(exc: ToolGatewayError) -> str:
    """PROVIDER_ERROR reads as a passing outage: a failed token refresh that may pass is one, an auth
    rejection never is."""
    return gateway_auth_code(exc) if isinstance(exc, GatewayAuthError) and not exc.retryable else "PROVIDER_ERROR"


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
