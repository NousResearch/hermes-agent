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
setting went Off never gets one. A connection that attached a chat before it declared (a
reconnecting app) takes the chat with the declaration that follows, when the chat's device is the
same computer on the same saved connection, the socket is still attached, and no newer attach or
submit took the chat since (:func:`declare`).

The turn reads the session's device for its agent build (:func:`turn_device`: the agent-cache
signature carries its fingerprint, the build scope hands it to the agent) and binds the turn's task
key to the route for the turn's length (:func:`bind_turn`), which is how ``tools.user_device`` finds
it. Every ``device.*`` request goes to the declaring transport ALONE and only it may settle it
(``gateway.session_server_requests.ask_transport``): a Webapp viewer of the same chat never sees one.

Routes are keyed by ``(profile id, session id)``: one process serves many profiles. The setting is
per agent: a profile in ``off_profiles`` or omitted from an explicit ``on_profiles`` takes the
declaration as Off (the Desktop still refuses every request for it on its own). That Off is the
declaring saved connection's alone (``connection_id``): two saved connections to this backend share the
device id but each keeps its own per-agent settings. Every request names the session's profile
(``profile``), which is the agent the app judges.
"""
from __future__ import annotations

import itertools
import threading
import weakref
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
        self.attach_order = itertools.count(1)  # Attach/submit order, not device declaration order.
        self.owner_order = 0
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
        if live is not None and not _allows_user_device(self.authority, self.session_id):
            release_session_devices(self.authority, [self.session_id])
            raise DeviceRequestError(0, "Execution on this computer is only available in local chats")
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
                                     else "the Hermes Desktop app is not connected", outcome_unknown=True)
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
    route is withdrawn). A chat of the same computer and saved connection that it attached before
    declaring moves to it too, while it is still attached and no newer attach or submit took the
    chat. On a draining owner only its withdrawals apply (:func:`withdraw_only`)."""
    if _draining():
        withdraw_only(transport, device)
        return
    device_id = device.get("device_id") if device else None
    connection_id = device.get("connection_id", "") if device else None
    device_off = not device or _whole_device_off(device)
    with _lock:
        transport.user_device = dict(device) if device else None
        pending = getattr(transport, "pending_device_attaches", None)
        if pending is not None:
            transport.pending_device_attaches = None  # consume on any declaration, including null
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
            # it (two windows on one connection each keep their own chats). The exception is a chat this socket
            # attached before it declared (a reconnecting app sends its attach first): that attach had no device
            # to note (``note_connection``), so this declaration takes the chat as the attach would have, whether
            # or not the old socket looks closed yet, unless a newer attach or submit took it since. A chat it is
            # not attached to stays: its requests would hang, since only an attached connection may answer them
            # (``session_server_requests.may_settle``).
            order = pending.get(route, 0) if own and pending is not None else 0
            late = (order > route.owner_order and _allows_user_device(route.authority, route.session_id)
                    and _attached(route, transport))
            if not (mine or late or (route.withdrawn and (own or (same and route.device_off)))):
                continue
            elif same:
                # A route naming its agent keeps its grants: the app revoked only the changed agent's, and a
                # revoked one is refused (4403) and asked for again (terminal_backends/device.py). One that
                # cannot name it (the legacy sidecar) cannot tell, so it forgets them as before.
                if not route.names_owner:
                    route.grants.drop()
                if late:
                    route.owner_order = order
                route.redeclare(device, transport)
            else:
                _routes[key] = type(route)(route.authority, route.session_id, device, transport)


def _attached(route: SessionDeviceRoute, transport) -> bool:
    """True when *transport* is attached to the route's live session (a legacy sidecar route has none)."""
    stream = getattr(route.authority.sessions.get(route.session_id), "event_stream", None)
    return stream is not None and stream.fanout.contains(transport)


def _whole_device_off(device: Mapping[str, Any]) -> bool:
    return device.get("mode") == "off" and not device.get("connection_id")


def _is_local_source(source) -> bool:
    return source is not None and source.platform == Platform.LOCAL


def _allows_user_device(authority, session_id) -> bool:
    """True only when *session_id* is an explicitly local conversation (``Platform.LOCAL``), or belongs
    to an authority that explicitly opts in via ``allows_unregistered_local_device`` (the legacy
    local-only sidecar). Every messaging-platform conversation (channels, groups, DMs — including the
    operator's own messaging DMs) and any unregistered or source-less authority session fails closed so
    neither its turns nor delegated children can reach the user's computer."""
    if getattr(authority, "allows_unregistered_local_device", False):
        return True
    source = getattr(authority.sessions.get(session_id), "source", None)
    return _is_local_source(source)


def release_if_not_local(authority, session_id, source) -> None:
    """Withdraw *session_id*'s sticky device route as soon as its live source stops being local."""
    if not _is_local_source(source):
        release_session_devices(authority, [session_id])


def _narrow_declaration(own: Mapping[str, Any], device: Mapping[str, Any]) -> dict:
    """While draining, a later declaration can only remove profiles from this socket."""
    if device.get("mode") == "off":
        return dict(device)
    narrowed = dict(own)
    before = list(own.get("off_profiles") or ())
    narrowed["off_profiles"] = before + [name for name in device.get("off_profiles") or () if name not in before]
    allowed = device.get("on_profiles")
    if allowed is not None:
        previous = own.get("on_profiles")
        narrowed["on_profiles"] = [name for name in allowed if previous is None or name in previous]
    return narrowed


def withdraw_only(transport, device: Optional[Mapping[str, Any]]) -> None:
    """A draining owner's view of ``client.capabilities {device}``: withdraw the matching EXISTING routes
    and nothing else. Never declares, re-homes or installs a device (the socket keeps none), never
    reactivates a route: the owner is about to exit, and the next one gets the full declaration."""
    device_off = not device or _whole_device_off(device)
    device_id = device.get("device_id") if device else None
    connection_id = device.get("connection_id", "") if device else None
    own = getattr(transport, "user_device", None)
    if isinstance(own, Mapping):
        # The socket's own declaration only loses access too, so nothing stale is left to re-declare.
        if device_off:
            transport.user_device = dict(device) if device else None
        elif (own.get("device_id") == device_id and own.get("connection_id", "") == connection_id
              and own.get("mode") != "off"):
            transport.user_device = _narrow_declaration(own, device)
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
    profile = _profile_label(authority.profile_id)
    allowed = device.get("on_profiles")
    return (device.get("mode") == "off" or profile in (device.get("off_profiles") or ())
            or (allowed is not None and profile not in allowed))


def note_connection(authority, session_id, transport, *, route_type: type[SessionDeviceRoute] = SessionDeviceRoute) -> None:
    """A connection attached to or submitted in *session_id*: a device-declaring one becomes the
    session's sticky device; any other changes nothing yet, and its attach is remembered for its next
    declaration (:func:`declare`). *route_type* is how its requests travel (the legacy sidecar's:
    ``tui_gateway/user_device_sidecar.py``)."""
    key = _key(authority, session_id)
    with _lock:
        if not _allows_user_device(authority, session_id):
            return
        device = getattr(transport, "user_device", None)
        route = _routes.get(key)
        if not isinstance(device, Mapping):
            # Remember only existing routes. A viewer can stay open longer than the chats it views.
            if route is not None and not _draining(authority) and _attached(route, transport):
                pending = getattr(transport, "pending_device_attaches", None)
                if pending is None:
                    pending = transport.pending_device_attaches = weakref.WeakKeyDictionary()
                pending[route] = next(route.attach_order)
            return
        if _draining(authority):
            # A draining attach cannot take ownership, so a scoped Off only reaches its own connection.
            whole_device = _whole_device_off(device)
            if (route is not None and not route.withdrawn and _is_off(device, authority)
                    and route.descriptor.get("device_id") == device.get("device_id")
                    and (whole_device or route.descriptor.get("connection_id", "") == device.get("connection_id", ""))):
                route.withdraw(device_off=whole_device)
            return
        if route is not None and route.descriptor.get("device_id") == device.get("device_id"):
            route.owner_order = next(route.attach_order)
            if _is_off(device, authority):  # reconnected with the setting Off: the chat keeps the device, withdrawn
                # Its owner moves with it (the attaching connection's setting judges it now); the facts stay, an
                # Off declaration carries none.
                route.transport = transport
                route.descriptor = {**route.descriptor, "connection_id": device.get("connection_id", "")}
                route.withdraw(device_off=_whole_device_off(device))
            else:
                route.redeclare(device, transport)  # a reconnect keeps the chat's grants (unless it was Off)
            return
        if _is_off(device, authority):
            return  # a chat that never had this device does not get it while the setting is Off
        _routes[key] = route_type(authority, str(session_id), device, transport)


def session_route(authority, session_id) -> Optional[SessionDeviceRoute]:
    """The session's sticky device route; a session with none adopts a device-declaring viewer that
    is attached right now (it declared after it attached)."""
    if not _allows_user_device(authority, session_id):
        # Release any stale route if the session's source ceased to be local (e.g. after /handoff).
        release_session_devices(authority, [session_id])
        return None
    with _lock:
        route = _routes.get(_key(authority, session_id))
    if route is not None:
        return route
    stream = getattr(authority.sessions.get(session_id), "event_stream", None)
    transports = stream.fanout.transports() if stream is not None else []
    for transport in reversed(transports):
        declared = getattr(transport, "user_device", None)
        if isinstance(declared, Mapping) and not _is_off(declared, authority):
            note_connection(authority, session_id, transport)
            with _lock:
                return _routes.get(_key(authority, session_id))
    return None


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
