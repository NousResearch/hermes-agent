"""The user's own computer behind a session: sticky device routes and their targeted requests.

A Hermes Desktop app that reaches this backend from ANOTHER machine may declare the computer it runs
on (``client.capabilities {device}``, recorded on the transport by :func:`declare` from
``tui_gateway/connection_capabilities.py``). Each live session then has a **sticky device**: the
descriptor and transport of the most recent device-declaring connection that attached to it or
submitted in it (:func:`note_connection`). It changes only when that connection re-declares (a new
mode) or another device attaches. A disconnect does NOT drop it, so a notification or cron turn
builds the same tools and prompt, and a ``device="user"`` call fails with the not-connected error
until the app is back. ``device: null`` (the user turned the setting Off) does not drop it either:
the route is **withdrawn**, same fingerprint, so the schema and prompt stay (no cache break) and a
``device="user"`` call is refused at once with the turned-off error; the same device declaring
again (on any connection) un-withdraws it with no grants. A session that had no device when the
setting went Off never gets one.

The turn reads the session's device for its agent build (:func:`turn_device`: the agent-cache
signature carries its fingerprint, the build scope hands it to the agent) and binds the turn's task
key to the route for the turn's length (:func:`bind_turn`), which is how ``tools.user_device`` finds
it. Every ``device.*`` request goes to the declaring transport ALONE and only it may settle it
(``gateway.session_server_requests.ask_transport``): a Webapp viewer of the same chat never sees one.

Routes are keyed by ``(profile id, session id)``: one process serves many profiles. The setting is
per agent: a declaration's ``off_profiles`` names the profiles it is Off for, and for their sessions the
declaration counts as Off (the Desktop still refuses every request for them on its own). That Off is the
declaring saved connection's alone (``connection_id``): two saved connections to this backend share the
device id but each keeps its own per-agent settings. Every request names the session's profile
(``profile``), which is the agent the app judges.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Mapping, Optional

from gateway.config import Platform
from gateway.session_controls import _profile_label
from gateway.session_server_requests import ask_transport
from tools.user_device.descriptor import device_fingerprint
from tools.user_device.binding import bind_turn_route, unbind_turn_route
from tools.user_device.routes import DeviceRequestError, GrantBook, forget_route


class SessionDeviceRoute:
    """One session's user device: the ``tools.user_device.DeviceRoute`` the tools talk to."""

    names_owner = True  # every request names the session's profile (``request``)

    def __init__(self, authority, session_id: str, descriptor: Mapping[str, Any], transport) -> None:
        self.authority = authority
        self.session_id = session_id
        self.descriptor = dict(descriptor)
        self.transport = transport
        self.grants = GrantBook()
        self.withdrawn = False
        self.device_off = False  # withdrawn because the whole computer went Off, not just this agent

    def withdraw(self, *, device_off: bool = False) -> None:
        self.withdrawn, self.device_off = True, device_off
        self.grants.drop()

    def redeclare(self, descriptor: Mapping[str, Any], transport) -> None:
        """The same device declared again (a mode change, a reconnect, or On after Off)."""
        if self.withdrawn:
            self.withdrawn = False
            self.grants.drop()
        self.transport, self.descriptor = transport, dict(descriptor)

    def connected(self) -> bool:
        declared = getattr(self.transport, "user_device", None)
        return (not self.withdrawn and self.transport is not None and not getattr(self.transport, "closed", False)
                and isinstance(declared, Mapping) and declared.get("device_id") == self.descriptor.get("device_id"))

    def request(self, method: str, params: dict, *, timeout: float,
                cancelled: Callable[[], bool] = lambda: False) -> dict:
        live = self.authority.sessions.get(self.session_id)
        if self.withdrawn:
            raise DeviceRequestError(0, "the user turned off Execution on this computer")
        if live is None or not self.connected():
            raise DeviceRequestError(0, "the Hermes Desktop app is not connected")
        # The owning profile rides every request: the app judges that agent's setting, never the one on screen.
        owned = {**params, "profile": _profile_label(self.authority.profile_id)}
        result, error = ask_transport(live.event_stream, self.session_id, method, owned,
                                      target=self.transport, cancelled=cancelled, timeout=timeout)
        if error is not None:
            code = error.get("code")
            raise DeviceRequestError(code if isinstance(code, int) else 0, str(error.get("message") or "refused"))
        if not isinstance(result, dict):
            raise DeviceRequestError(0, "the Hermes Desktop app did not answer" if self.connected()
                                     else "the Hermes Desktop app is not connected")
        return result


_lock = threading.Lock()
_routes: dict[tuple[str, str], SessionDeviceRoute] = {}


def _key(authority, session_id) -> tuple[str, str]:
    return str(authority.profile_id), str(session_id)


#: True while the owner serving this request is in a restart's after-turn wait (set by the WS dispatch).
_owner_draining: ContextVar[bool] = ContextVar("owner_draining", default=False)


@contextmanager
def owner_draining(draining: bool):
    """Mark the requests dispatched inside as served by a draining owner (gateway/session_controls.py,
    tui_gateway/ws.py)."""
    token = _owner_draining.set(bool(draining))
    try:
        yield
    finally:
        _owner_draining.reset(token)


def _draining(authority=None) -> bool:
    """While the owner drains, this bridge only takes devices away. It never declares, installs, re-homes
    or reactivates, whatever the path (``client.hello``, ``client.capabilities``, a subscribe/resume, a
    redeclare): the owner is about to exit and the next one gets the full declaration."""
    return _owner_draining.get() or bool(getattr(getattr(authority, "runner", None), "_draining", False))


def declare(transport, device: Optional[Mapping[str, Any]]) -> None:
    """``client.capabilities {device}``: record it on *transport* and move every session whose
    sticky device is this connection to the new declaration (``None``: the setting went Off, the
    route is withdrawn). On a draining owner only its withdrawals apply (:func:`withdraw_only`)."""
    if _draining():
        withdraw_only(transport, device)
        return
    transport.user_device = dict(device) if device else None
    device_id = device.get("device_id") if device else None
    connection_id = device.get("connection_id", "") if device else None
    device_off = not device or device.get("mode") == "off"
    with _lock:
        for key, route in list(_routes.items()):
            mine = route.transport is transport
            same = device_id is not None and route.descriptor.get("device_id") == device_id
            # The whole computer Off reaches its routes from whichever of its connections, and so does On again.
            # One agent's setting is per saved connection: it reaches the routes that connection declared, on any
            # of its sockets, and never another saved connection's to this backend (same device id).
            own = same and route.descriptor.get("connection_id", "") == connection_id
            if device_off:
                if mine or same:
                    route.withdraw(device_off=True)
                continue
            if _is_off(device, route.authority):
                if own:
                    route.withdraw()
                continue
            # Only a withdrawn route is re-homed to the declaring socket: a live one stays on the socket serving
            # it (two windows on one connection each keep their own chats).
            if not (mine or (route.withdrawn and (own or (same and route.device_off)))):
                continue
            elif same:
                # A route naming its agent keeps its grants: the app revoked only the changed agent's, and a
                # revoked one is refused (4403) and asked for again (terminal_backends/device.py). One that
                # cannot name it (the legacy sidecar) cannot tell, so it forgets them as before.
                if not route.names_owner:
                    route.grants.drop()
                route.redeclare(device, transport)
            else:
                _routes[key] = type(route)(route.authority, route.session_id, device, transport)


def _messaging_conversation(authority, session_id) -> bool:
    """*session_id* is a messaging platform's conversation (a channel, a group, someone's DM): a Desktop
    opening it only reads it. Its turns come from that platform's senders, never from the person at
    that computer, so it never becomes the conversation's device (nor reaches a child it delegates)."""
    source = getattr(authority.sessions.get(session_id), "source", None)
    return source is not None and source.platform != Platform.LOCAL


def withdraw_only(transport, device: Optional[Mapping[str, Any]]) -> None:
    """A draining owner's view of ``client.capabilities {device}``: withdraw the matching EXISTING routes
    and nothing else. Never declares, re-homes or installs a device (the socket keeps none), never
    reactivates a route: the owner is about to exit, and the next one gets the full declaration."""
    device_off = not device or device.get("mode") == "off"
    device_id = device.get("device_id") if device else None
    connection_id = device.get("connection_id", "") if device else None
    own = getattr(transport, "user_device", None)
    if isinstance(own, Mapping):
        # The socket's own declaration only loses access too, so nothing stale is left to re-declare.
        if device_off:
            transport.user_device = dict(device) if device else None
        elif own.get("device_id") == device_id and own.get("mode") != "off":
            before = list(own.get("off_profiles") or ())
            added = [name for name in device.get("off_profiles") or () if name not in before]
            if added:
                transport.user_device = {**own, "off_profiles": before + added}
    with _lock:
        for route in _routes.values():
            mine = route.transport is transport
            same = device_id is not None and route.descriptor.get("device_id") == device_id
            if device_off:
                if mine or same:
                    route.withdraw(device_off=True)
            elif (same and route.descriptor.get("connection_id", "") == connection_id
                  and not route.withdrawn and _is_off(device, route.authority)):
                route.withdraw()  # an agent turned Off on this saved connection


def _is_off(device: Mapping[str, Any], authority) -> bool:
    """The declaration is Off for *authority*'s agent (``mode: "off"``, or its profile is in
    ``off_profiles``): it withdraws, never grants."""
    return device.get("mode") == "off" or _profile_label(authority.profile_id) in (device.get("off_profiles") or ())


def note_connection(authority, session_id, transport, *, route_type: type[SessionDeviceRoute] = SessionDeviceRoute) -> None:
    """A connection attached to or submitted in *session_id*: a device-declaring one becomes the
    session's sticky device; any other changes nothing. *route_type* is how its requests travel
    (the legacy sidecar's: ``tui_gateway/user_device_sidecar.py``)."""
    device = getattr(transport, "user_device", None)
    if not isinstance(device, Mapping) or _messaging_conversation(authority, session_id):
        return
    key = _key(authority, session_id)
    if _draining(authority):
        # Draining: an attach never installs, re-homes or reactivates; a socket whose setting is Off for
        # this chat still withdraws it.
        with _lock:
            route = _routes.get(key)
            if (route is not None and not route.withdrawn and _is_off(device, authority)
                    and route.descriptor.get("device_id") == device.get("device_id")):
                route.withdraw(device_off=device.get("mode") == "off")
        return
    with _lock:
        route = _routes.get(key)
        if route is not None and route.descriptor.get("device_id") == device.get("device_id"):
            if _is_off(device, authority):  # reconnected with the setting Off: the chat keeps the device, withdrawn
                # Its owner moves with it (the attaching connection's setting judges it now); the facts stay, an
                # Off declaration carries none.
                route.transport = transport
                route.descriptor = {**route.descriptor, "connection_id": device.get("connection_id", "")}
                route.withdraw(device_off=device.get("mode") == "off")
            else:
                route.redeclare(device, transport)  # a reconnect keeps the chat's grants (unless it was Off)
            return
        if _is_off(device, authority):
            return  # a chat that never had this device does not get it while the setting is Off
        _routes[key] = route_type(authority, str(session_id), device, transport)


def session_route(authority, session_id) -> Optional[SessionDeviceRoute]:
    """The session's sticky device route; a session with none adopts a device-declaring viewer that
    is attached right now (it declared after it attached)."""
    with _lock:
        route = _routes.get(_key(authority, session_id))
    if route is not None:
        if not _messaging_conversation(authority, session_id):
            return route
        # ``/handoff`` moved this Desktop chat onto a messaging platform since it took the device: its
        # turns now come from that platform's senders, so the computer lets go of it (and its children).
        release_session_devices(authority, [session_id])
        return None
    stream = getattr(authority.sessions.get(session_id), "event_stream", None)
    transports = stream.fanout.transports() if stream is not None else []
    for transport in reversed(transports):
        declared = getattr(transport, "user_device", None)
        if isinstance(declared, Mapping) and not _is_off(declared, authority):
            note_connection(authority, session_id, transport)
            with _lock:
                return _routes.get(_key(authority, session_id))
    return None


def device_presence(authority, *, device_id: Optional[str] = None,
                    session_id: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Liveness of a device this backend knows, for a routine's pre-fire check (``cron/scheduler_device.py``).

    *session_id*: that chat's sticky device. *device_id*: a device any of this agent's chats has.
    ``None`` when no such device ever declared itself here; else ``{device_id, hostname, connected}``,
    ``connected`` True only while its declaring connection is open and the setting is On for this agent."""
    if session_id is not None:
        route = session_route(authority, session_id)
        routes = [route] if route is not None else []
    else:
        with _lock:
            routes = [r for (pid, _sid), r in _routes.items()
                      if pid == str(authority.profile_id) and r.descriptor.get("device_id") == device_id]
    if not routes:
        return None
    live = next((r for r in routes if r.connected()), routes[0])
    return {"device_id": live.descriptor.get("device_id"), "hostname": live.descriptor.get("hostname") or "",
            "connected": live.connected()}


def release_session_devices(authority, session_ids) -> None:
    """Closed or evicted sessions let go of their device routes (and the connections those hold)."""
    with _lock:
        released = [_routes.pop(_key(authority, sid), None) for sid in session_ids]
    for route in released:
        if route is not None:
            route.withdraw()  # a device environment still cached for it refuses at once
            forget_route(route)


def _owner(turn):
    return getattr(turn, "_approval_owner", None)


def _turn_route(turn) -> Optional[SessionDeviceRoute]:
    """The route the turn's agent is built for, read once per turn (``None`` pinned too)."""
    if not hasattr(turn, "_user_device_route"):
        owner = _owner(turn)
        turn._user_device_route = session_route(owner[0], owner[1]) if owner is not None else None
    return turn._user_device_route


def turn_device(turn) -> Optional[Mapping[str, Any]]:
    """The descriptor the turn's agent is built for (``None``: no device, or not a session turn).
    The cache signature, the build and :func:`bind_turn` see the same device."""
    route = _turn_route(turn)
    return route.descriptor if route is not None else None


def turn_device_fingerprint(turn) -> str:
    return device_fingerprint(turn_device(turn))


def bind_turn(turn):
    """Route the turn's ``device="user"`` calls (task key ``ctx.session_id``) to its session's
    device; returns the token :func:`release_turn` takes (``None`` when there is no device).
    Another computer that took the chat over since the agent was built gets nothing this turn:
    the agent describes the first one."""
    owner = _owner(turn)
    route = session_route(owner[0], owner[1]) if owner is not None else None
    task_id = str(getattr(getattr(turn, "_ctx", None), "session_id", "") or (owner[1] if owner else ""))
    if route is None or not task_id:
        return None
    if hasattr(turn, "_user_device_route") and _device_id(turn._user_device_route) != _device_id(route):
        return None
    return bind_turn_route(task_id, route)


def _device_id(route: Optional[SessionDeviceRoute]):
    return route.descriptor.get("device_id") if route is not None else None


def release_turn(token) -> None:
    unbind_turn_route(token)
