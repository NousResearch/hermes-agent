"""The user's own computer behind a session: sticky device routes and their targeted requests.

A Hermes Desktop app that reaches this backend from ANOTHER machine may declare the computer it runs
on (``client.capabilities {device}``, recorded on the transport by :func:`declare` from
``tui_gateway/connection_capabilities.py``). Each live session then has a **sticky device**: the
descriptor and transport of the most recent device-declaring connection that attached to it or
submitted in it (:func:`note_connection`). It changes only when that connection re-declares (a new
mode, or ``device: null`` when the user turned the setting Off) or another device attaches; a
disconnect does NOT drop it, so a notification or cron turn builds the same tools and prompt, and a
``device="user"`` call fails with the not-connected error until the app is back.

The turn reads the session's device for its agent build (:func:`turn_device`: the agent-cache
signature carries its fingerprint, the build scope hands it to the agent) and binds the turn's task
key to the route for the turn's length (:func:`bind_turn`), which is how ``tools.user_device`` finds
it. Every ``device.*`` request goes to the declaring transport ALONE and only it may settle it
(``gateway.session_server_requests.ask_transport``): a Webapp viewer of the same chat never sees one.

Routes are keyed by ``(profile id, session id)``: one process serves many profiles.
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Mapping, Optional

from gateway.session_server_requests import ask_transport
from tools.user_device.descriptor import device_fingerprint
from tools.user_device.binding import bind_turn_route, unbind_turn_route
from tools.user_device.routes import DeviceRequestError, GrantBook


class SessionDeviceRoute:
    """One session's user device: the ``tools.user_device.DeviceRoute`` the tools talk to."""

    def __init__(self, authority, session_id: str, descriptor: Mapping[str, Any], transport) -> None:
        self.authority = authority
        self.session_id = session_id
        self.descriptor = dict(descriptor)
        self.transport = transport
        self.grants = GrantBook()

    def connected(self) -> bool:
        declared = getattr(self.transport, "user_device", None)
        return (self.transport is not None and not getattr(self.transport, "closed", False)
                and isinstance(declared, Mapping) and declared.get("device_id") == self.descriptor.get("device_id"))

    def request(self, method: str, params: dict, *, timeout: float,
                cancelled: Callable[[], bool] = lambda: False) -> dict:
        live = self.authority.sessions.get(self.session_id)
        if live is None or not self.connected():
            raise DeviceRequestError(0, "the Hermes Desktop app is not connected")
        result, error = ask_transport(live.event_stream, self.session_id, method, dict(params),
                                      target=self.transport, cancelled=cancelled, timeout=timeout)
        if error is not None:
            code = error.get("code")
            raise DeviceRequestError(code if isinstance(code, int) else 0, str(error.get("message") or "refused"))
        if not isinstance(result, dict):
            raise DeviceRequestError(0, "the Hermes Desktop app did not answer")
        return result


_lock = threading.Lock()
_routes: dict[tuple[str, str], SessionDeviceRoute] = {}


def _key(authority, session_id) -> tuple[str, str]:
    return str(authority.profile_id), str(session_id)


def declare(transport, device: Optional[Mapping[str, Any]]) -> None:
    """``client.capabilities {device}``: record it on *transport* and move every session whose
    sticky device is this connection to the new declaration (``None``: the setting went Off)."""
    transport.user_device = dict(device) if device else None
    with _lock:
        for key, route in list(_routes.items()):
            if route.transport is not transport:
                continue
            if not device:
                _routes.pop(key)
            elif device.get("device_id") == route.descriptor.get("device_id"):
                route.descriptor = dict(device)
                route.grants.drop()  # the app forgets its grants when the setting changes
            else:
                _routes[key] = SessionDeviceRoute(route.authority, route.session_id, device, transport)


def note_connection(authority, session_id, transport) -> None:
    """A connection attached to or submitted in *session_id*: a device-declaring one becomes the
    session's sticky device; any other changes nothing."""
    device = getattr(transport, "user_device", None)
    if not isinstance(device, Mapping):
        return
    key = _key(authority, session_id)
    with _lock:
        route = _routes.get(key)
        if route is not None and route.descriptor.get("device_id") == device.get("device_id"):
            route.transport, route.descriptor = transport, dict(device)  # a reconnect keeps the chat's grants
            return
        _routes[key] = SessionDeviceRoute(authority, str(session_id), device, transport)


def session_route(authority, session_id) -> Optional[SessionDeviceRoute]:
    """The session's sticky device route; a session with none adopts a device-declaring viewer that
    is attached right now (it declared after it attached)."""
    with _lock:
        route = _routes.get(_key(authority, session_id))
    if route is not None:
        return route
    stream = getattr(authority.sessions.get(session_id), "event_stream", None)
    transports = stream.fanout.transports() if stream is not None else []
    for transport in reversed(transports):
        if isinstance(getattr(transport, "user_device", None), Mapping):
            note_connection(authority, session_id, transport)
            with _lock:
                return _routes.get(_key(authority, session_id))
    return None


def _owner(turn):
    return getattr(turn, "_approval_owner", None)


def turn_device(turn) -> Optional[Mapping[str, Any]]:
    """The descriptor the turn's agent is built for (``None``: no device, or not a session turn)."""
    owner = _owner(turn)
    if owner is None:
        return None
    route = session_route(owner[0], owner[1])
    return route.descriptor if route is not None else None


def turn_device_fingerprint(turn) -> str:
    return device_fingerprint(turn_device(turn))


def bind_turn(turn):
    """Route the turn's ``device="user"`` calls (task key ``ctx.session_id``) to its session's
    device; returns the token :func:`release_turn` takes (``None`` when there is no device)."""
    owner = _owner(turn)
    route = session_route(owner[0], owner[1]) if owner is not None else None
    task_id = str(getattr(getattr(turn, "_ctx", None), "session_id", "") or (owner[1] if owner else ""))
    if route is None or not task_id:
        return None
    return bind_turn_route(task_id, route)


def release_turn(token) -> None:
    unbind_turn_route(token)
