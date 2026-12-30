"""The user's computer for a legacy sidecar session.

A Desktop remote connection to a backend with no session authority (a standalone ``hermes
dashboard``: ``tui_gateway/ws.py::_authority_connection`` returns None and requests go to the
legacy ``server.dispatch``) runs its agent here, not in ``gateway/``. It gets the same sticky,
withdrawable device routes (``gateway.user_device_bridge``: one table, one declare/withdraw path)
and the same tool side (``tools.user_device``); only the request transport differs: a sidecar
``tui_gateway.server_requests.send`` pinned to the declaring socket, which only that socket may
settle. Sidecar session ids are unique in this process, so the routes share one owner key.
"""
from __future__ import annotations

import logging
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional

from gateway.user_device_bridge import SessionDeviceRoute, note_connection, session_route
from tui_gateway import server_requests
from tui_gateway.transport import FanoutTransport


class _SidecarOwner:
    """The route-table owner for sidecar sessions (no live-session table: viewers are noted directly)."""

    profile_id = "tui-gateway-sidecar"
    sessions: Mapping[str, Any] = MappingProxyType({})
    allows_unregistered_local_device = True


_OWNER = _SidecarOwner()
_ENABLED_MODES = frozenset({"ask", "always"})
logger = logging.getLogger(__name__)


class SidecarDeviceRoute(SessionDeviceRoute):
    """``SessionDeviceRoute`` whose requests ride the sidecar's server-request registry."""

    names_owner = False  # its owner is synthetic: the app judges the machine's strictest setting

    def request(self, method: str, params: dict, *, timeout: float,
                cancelled: Callable[[], bool] = lambda: False) -> dict:
        from tools.user_device.routes import DeviceRequestError

        if self.withdrawn:
            raise DeviceRequestError(0, "the user turned off Execution on this computer")
        if not self.connected():
            raise DeviceRequestError(0, "the Hermes Desktop app is not connected")
        # An interrupt settles it through ``server_requests.cancel(sid)``; an error answer is a refusal.
        # A forgotten grant (4403) lets DeviceEnvironment ask again, unlike a timeout or cancellation.
        result = server_requests.send(
            method, self.session_id, dict(params), timeout=timeout, transport=self.transport, error_type=DeviceRequestError
        )
        if not isinstance(result, dict):
            raise DeviceRequestError(0, "the Hermes Desktop app did not answer", outcome_unknown=True)
        return result


def _peers(transport: Any) -> list:
    return transport.transports() if isinstance(transport, FanoutTransport) else [transport]


def _declared(peer: Any) -> Optional[Mapping[str, Any]]:
    device = getattr(peer, "user_device", None)
    return device if isinstance(device, Mapping) else None


def declares_device(transport: Any) -> bool:
    """True when *transport* (or a fanout peer) is a Desktop connection with Execution on this computer
    enabled (a ``mode: "off"`` declaration offers nothing)."""
    return any((d := _declared(peer)) is not None and d.get("mode") in _ENABLED_MODES for peer in _peers(transport))


def note(sid: str, transport: Any) -> Optional[Mapping[str, Any]]:
    """*transport* attached to or submitted in sidecar session *sid*; returns the session's device
    descriptor (what its agent is built for), ``None`` without one."""
    # A chat shared with a web viewer holds a FanoutTransport: the declaring Desktop is one of its peers. Once
    # the chat has a device, another computer viewing it never takes it over (only submitting from it does,
    # through the submitting socket itself); its own computer's peers still follow it across a reconnect.
    route = session_route(_OWNER, sid) if isinstance(transport, FanoutTransport) else None
    owner = route.descriptor.get("device_id") if route is not None else None
    for peer in _peers(transport):
        declared = _declared(peer)
        if peer is not None and (owner is None or (declared or {}).get("device_id") == owner):
            note_connection(_OWNER, sid, peer, route_type=SidecarDeviceRoute)
    route = session_route(_OWNER, sid)
    return route.descriptor if route is not None else None


def agent_is_stale(sid: str, agent: Any, transport: Any) -> bool:
    """True when sidecar session *sid* can now reach a different computer than *agent* was built for."""
    from tools.user_device.descriptor import agent_user_device, device_fingerprint

    return device_fingerprint(note(sid, transport)) != device_fingerprint(agent_user_device(agent))


def sync_agent(sid: str, session: dict, rebuild: Callable[[], Any]) -> None:
    """Rebuild the session's agent once when the user's computer it can reach changed (execution turned
    On in a chat that started without it, or another computer): its tools and prompt are built for one
    device. Off keeps the same device, withdrawn: same fingerprint, no rebuild, the prompt cache holds."""
    agent = session.get("agent")
    if agent is None or not agent_is_stale(sid, agent, session.get("transport")):
        return
    try:
        rebuild()  # the session's own rebuild (``_rebuild_session_agent``, bound on the server)
    except Exception:  # the turn still runs on the agent it has
        logger.warning("User-device agent sync failed for %s", sid, exc_info=True)


def build_scope(sid: str, transport: Any):
    """The agent-build scope for sidecar session *sid*: built for its device (``user_device_build_scope``)."""
    from tools.user_device.descriptor import user_device_build_scope

    return user_device_build_scope(note(sid, transport))


def bind(sid: str, task_id: str, transport: Any):
    """Route the turn's ``device="user"`` calls (task key *task_id*) to the session's device; the
    token goes to :func:`release`."""
    note(sid, transport)
    route = session_route(_OWNER, sid)
    if route is None or not task_id:
        return None
    from tools.user_device.binding import bind_turn_route

    return bind_turn_route(task_id, route)


def release(token) -> None:
    if token is None:
        return
    from tools.user_device.binding import unbind_turn_route

    unbind_turn_route(token)
