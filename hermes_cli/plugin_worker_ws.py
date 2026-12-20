"""Plugin worker WebSocket seam: launch-profile plugins serving outbound worker
connections over ``/api/ws`` using ``hermes-worker.<plugin_id>.v<N>`` subprotocols.

Bound into ``PluginContext`` (``from hermes_cli.plugin_worker_ws import ...``), so
``register_worker_ws_handler`` inherits the abandoned-load guard of every ``register_*``
method and unloads with the ledger.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from hermes_cli.plugins_ledger import PluginRegistration

if TYPE_CHECKING:  # pragma: no cover
    from starlette.websockets import WebSocket

logger = logging.getLogger("hermes_cli.plugins")

__all__ = [
    "WorkerPrincipal",
    "WorkerUpgrade",
    "build_worker_upgrade",
    "invoke_worker_authorize",
    "register_worker_ws_handler",
    "resolve_worker_ws_handler",
    "wrap_worker_ws",
]


@dataclass(frozen=True)
class WorkerUpgrade:
    """Sanitized WebSocket upgrade metadata passed to a plugin's ``authorize`` hook."""

    protocol: str
    path: str
    headers: Mapping[str, str]
    query_params: Mapping[str, str]
    client: tuple[str, int] | None
    profile_home: str


@dataclass(frozen=True)
class WorkerPrincipal:
    """Authenticated remote worker identity returned by a plugin's ``authorize`` hook."""

    device_id: str
    plugin_id: str
    token_id: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _WorkerWsEntry:
    protocol: str
    plugin_id: str
    handler: Callable[..., Any]
    authorize: Callable[..., Any]
    auth_header: str


def _stripped_credential_headers() -> frozenset[str]:
    from hermes_cli.web_server_plugin_profiles import _GATEWAY_CREDENTIAL_HEADERS

    return _GATEWAY_CREDENTIAL_HEADERS - {"host"}


def _strip_ticket_protocols(protocols: Iterable[str]) -> list[str]:
    from hermes_cli.web_server_boundary import (
        _DEVICE_WORKER_WS_TICKET_PROTOCOL_PREFIX,
        _GATEWAY_WS_TICKET_PROTOCOL_PREFIX,
        _PLUGIN_WS_TICKET_PROTOCOL_PREFIX,
    )

    prefixes = (
        _DEVICE_WORKER_WS_TICKET_PROTOCOL_PREFIX,
        _GATEWAY_WS_TICKET_PROTOCOL_PREFIX,
        _PLUGIN_WS_TICKET_PROTOCOL_PREFIX,
    )
    return [proto for proto in protocols if proto and not proto.startswith(prefixes)]


def register_worker_ws_handler(
    self: Any,
    protocol: str,
    handler: Callable[..., Any],
    *,
    authorize: Callable[..., Any],
    auth_header: str = "x-hermes-device-token",
) -> PluginRegistration | None:
    """Register a launch-profile worker WebSocket handler for ``hermes-worker.<plugin_id>.v<N>``."""
    from hermes_cli import plugins as facade
    from hermes_cli.web_server_plugin_profiles import _GATEWAY_CREDENTIAL_HEADERS

    if not callable(handler):
        raise TypeError(f"Plugin '{self.plugin_id}' register_worker_ws_handler() handler must be callable")
    if not callable(authorize):
        raise TypeError(f"Plugin '{self.plugin_id}' register_worker_ws_handler() authorize must be callable")
    if not isinstance(protocol, str) or not re.fullmatch(
        rf"hermes-worker\.{re.escape(self.plugin_id)}\.v[1-9][0-9]*", protocol
    ):
        raise ValueError(
            f"Plugin '{self.plugin_id}' register_worker_ws_handler() protocol {protocol!r} "
            f"must match 'hermes-worker.{self.plugin_id}.v<N>'"
        )
    if not isinstance(auth_header, str) or not auth_header.strip() or any(c in auth_header for c in "\r\n: \t"):
        raise ValueError(f"Plugin '{self.plugin_id}' register_worker_ws_handler() invalid auth_header {auth_header!r}")
    normalized_header = auth_header.strip().lower()
    if normalized_header in _GATEWAY_CREDENTIAL_HEADERS:
        raise ValueError(
            f"Plugin '{self.plugin_id}' register_worker_ws_handler() auth_header {auth_header!r} "
            "is a reserved gateway credential header"
        )
    launch_scope = facade.hermes_home_key(facade.get_process_hermes_home())
    if self._manager.scope_key != launch_scope:
        logger.warning(
            "Plugin '%s' tried to register worker WebSocket handler %s from profile scope %s; "
            "ignoring because worker WebSockets are owned by launch scope %s.",
            self.manifest.name, protocol, self._manager.scope_key, launch_scope,
        )
        return None
    entry = _WorkerWsEntry(
        protocol=protocol, plugin_id=self.plugin_id, handler=handler,
        authorize=authorize, auth_header=normalized_header,
    )
    return self._track_mapping_entry(
        "worker_ws_handler", protocol, self._manager._worker_ws_handlers, entry, None,
    )


async def resolve_worker_ws_handler(offered_protocols: Sequence[str]) -> _WorkerWsEntry | None:
    """Return the registered worker WS handler matching *offered_protocols*, else None."""
    from hermes_cli.web_server_boundary import _WORKER_WS_PROTOCOL_PREFIX

    candidates = [p for p in offered_protocols if isinstance(p, str) and p.startswith(_WORKER_WS_PROTOCOL_PREFIX)]
    if not candidates:
        return None
    from hermes_cli.plugins import _ensure_plugins_discovered, get_plugin_manager

    manager = get_plugin_manager()
    if not manager._discovered:
        manager = await asyncio.to_thread(_ensure_plugins_discovered)
    for proto in candidates:
        if (entry := manager._worker_ws_handlers.get(proto)) is not None:
            return entry
    return None


def build_worker_upgrade(ws: Any, protocol: str, profile_home: str) -> WorkerUpgrade:
    """Construct a sanitized :class:`WorkerUpgrade` from a WebSocket upgrade request."""
    stripped = _stripped_credential_headers()
    headers: dict[str, str] = {}
    for raw_name, value in ws.headers.items():
        name = raw_name.lower()
        if name in stripped:
            continue
        if name == "sec-websocket-protocol":
            kept = _strip_ticket_protocols(part.strip() for part in str(value).split(",") if part.strip())
            if not kept:
                continue
            value = ", ".join(kept)
        headers[name] = value
    client = (ws.client.host, ws.client.port) if ws.client else None
    return WorkerUpgrade(
        protocol=protocol,
        path=ws.url.path,
        headers=MappingProxyType(headers),
        query_params=MappingProxyType(dict(ws.query_params)),
        client=client,
        profile_home=profile_home,
    )


async def invoke_worker_authorize(entry: _WorkerWsEntry, upgrade: WorkerUpgrade) -> WorkerPrincipal | None:
    """Run ``entry.authorize(upgrade)`` fail-closed (sync off-loop, awaitables awaited)."""
    try:
        result = await asyncio.to_thread(entry.authorize, upgrade)
        if inspect.isawaitable(result):
            result = await result
    except Exception:
        logger.warning("Worker WebSocket authorize failed for protocol %s", entry.protocol, exc_info=True)
        return None
    if result is None:
        return None
    if not isinstance(result, WorkerPrincipal) or result.plugin_id != entry.plugin_id:
        logger.warning(
            "Worker WebSocket authorize for protocol %s returned invalid principal %r",
            entry.protocol, type(result).__name__,
        )
        return None
    return result


def wrap_worker_ws(
    scope: Mapping[str, Any],
    receive: Callable[..., Any],
    send: Callable[..., Any],
    protocol: str,
) -> WebSocket:
    """Wrap an ASGI WebSocket, stripping ticket subprotocols/credential headers and pinning ``protocol``."""
    from starlette.websockets import WebSocket

    stripped = {name.encode("latin-1") for name in _stripped_credential_headers()}
    kept_subprotocols = _strip_ticket_protocols(str(proto) for proto in (scope.get("subprotocols") or ()))
    new_headers: list[tuple[bytes, bytes]] = []
    for raw_name, raw_value in scope.get("headers") or ():
        lower_name = raw_name.lower()
        if lower_name in stripped:
            continue
        if lower_name == b"sec-websocket-protocol":
            parts = _strip_ticket_protocols(
                part.strip() for part in raw_value.decode("latin-1").split(",") if part.strip()
            )
            if parts:
                new_headers.append((raw_name, ", ".join(parts).encode("latin-1")))
            continue
        new_headers.append((raw_name, raw_value))
    new_scope = dict(scope)
    new_scope.pop("hermes.release_live_ws", None)
    new_scope["subprotocols"] = kept_subprotocols
    new_scope["headers"] = new_headers

    async def wrapped_send(message: dict[str, Any]) -> None:
        if message.get("type") == "websocket.accept":
            message = {**message, "subprotocol": protocol}
        await send(message)

    return WebSocket(new_scope, receive, wrapped_send)
