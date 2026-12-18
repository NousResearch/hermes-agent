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
import time
from typing import Any, Callable, Mapping, Optional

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


# Which computers this process can reach right now, for jobs that need one (cron/device_requirement.py):
# the connections declaring a device now (pruned once closed or Off) and, per device, when it last declared.
_declarers: dict[int, Any] = {}
_last_declared: dict[str, dict[str, Any]] = {}


def _prune_declarers() -> None:
    for key, t in list(_declarers.items()):
        if getattr(t, "closed", False) or not getattr(t, "user_device", None):
            del _declarers[key]


def _note_presence(transport, device: Optional[Mapping[str, Any]]) -> None:
    with _lock:
        _declarers[id(transport)] = transport
        _prune_declarers()
        if device and device.get("device_id"):
            _last_declared[str(device["device_id"])] = {
                "device_id": str(device["device_id"]), "hostname": str(device.get("hostname") or ""),
                "declared_at": time.time()}


def _names(entry: Mapping[str, Any]) -> set[str]:
    return {str(entry.get(k) or "").casefold() for k in ("device_id", "hostname")} - {""}


def device_presence(name: str, profile: str = "default") -> dict[str, Any]:
    """Whether the computer called *name* (its device id or host name) is connected to this process
    with Execution on this computer not turned Off (for the whole computer or for *profile*'s agent):
    ``{"online", "last_seen"}`` (``last_seen`` is the epoch of its latest declaration, ``None`` when it
    never connected to this process)."""
    wanted = str(name or "").strip().casefold()
    with _lock:
        _prune_declarers()
        transports = list(_declarers.values())
        seen = [e for e in _last_declared.values() if wanted in _names(e)]
    online = any(
        isinstance(d := getattr(t, "user_device", None), Mapping) and wanted in _names(d)
        and d.get("mode") != "off" and profile not in (d.get("off_profiles") or ())
        and not getattr(t, "closed", False)
        for t in transports)
    return {"online": bool(wanted) and online,
            "last_seen": max((e["declared_at"] for e in seen), default=None)}


def declare(transport, device: Optional[Mapping[str, Any]]) -> None:
    """``client.capabilities {device}``: record it on *transport* and move every session whose
    sticky device is this connection to the new declaration (``None``: the setting went Off, the
    route is withdrawn)."""
    transport.user_device = dict(device) if device else None
    _note_presence(transport, device)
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


def _is_off(device: Mapping[str, Any], authority) -> bool:
    """The declaration is Off for *authority*'s agent (``mode: "off"``, or its profile is in
    ``off_profiles``): it withdraws, never grants."""
    return device.get("mode") == "off" or _profile_label(authority.profile_id) in (device.get("off_profiles") or ())


def note_connection(authority, session_id, transport, *, route_type: type[SessionDeviceRoute] = SessionDeviceRoute) -> None:
    """A connection attached to or submitted in *session_id*: a device-declaring one becomes the
    session's sticky device; any other changes nothing. *route_type* is how its requests travel
    (the legacy sidecar's: ``tui_gateway/user_device_sidecar.py``)."""
    device = getattr(transport, "user_device", None)
    if not isinstance(device, Mapping):
        return
    key = _key(authority, session_id)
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
