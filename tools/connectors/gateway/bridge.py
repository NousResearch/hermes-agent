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
from tools.connectors.gateway.errors import GatewayAuthError, GatewayUnavailable, ToolGatewayError
from tools.connectors.gateway.files import execute_with_files, model_parameters
from tools.connectors.gateway.merge import fill_remote_failure, splice_remote_results
from tools.connectors.gateway.names import parse_connector_name, vendor_slug_candidates
from tools.managed_gateway_auth import connector_gateway_origin
from tools.managed_gateway_identity import CallRef
from tools.managed_tool_gateway import _live, peek_nous_access_token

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
