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

from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional

from gateway.user_device_bridge import SessionDeviceRoute, note_connection, session_route
from tools.user_device.binding import bind_turn_route, unbind_turn_route
from tools.user_device.descriptor import user_device_build_scope
from tools.user_device.routes import DeviceRequestError
from tui_gateway import server_requests
from tui_gateway.transport import FanoutTransport


class _SidecarOwner:
    """The route-table owner for sidecar sessions (no live-session table: viewers are noted directly)."""

    profile_id = "tui-gateway-sidecar"
    sessions: Mapping[str, Any] = MappingProxyType({})


_OWNER = _SidecarOwner()


class SidecarDeviceRoute(SessionDeviceRoute):
    """``SessionDeviceRoute`` whose requests ride the sidecar's server-request registry."""

    def request(self, method: str, params: dict, *, timeout: float,
                cancelled: Callable[[], bool] = lambda: False) -> dict:
        if self.withdrawn:
            raise DeviceRequestError(0, "the user turned off Execution on this computer")
        if not self.connected():
            raise DeviceRequestError(0, "the Hermes Desktop app is not connected")
        # An interrupt settles it through ``server_requests.cancel(sid)``; an error answer is a refusal.
        result = server_requests.send(method, self.session_id, dict(params), timeout=timeout, transport=self.transport)
        if not isinstance(result, dict):
            raise DeviceRequestError(0, "the Hermes Desktop app refused or did not answer")
        return result


def note(sid: str, transport: Any) -> Optional[Mapping[str, Any]]:
    """*transport* attached to or submitted in sidecar session *sid*; returns the session's device
    descriptor (what its agent is built for), ``None`` without one."""
    # A chat shared with a web viewer holds a FanoutTransport: the declaring Desktop is one of its peers.
    peers = transport.transports() if isinstance(transport, FanoutTransport) else [transport]
    for peer in peers:
        if peer is not None:
            note_connection(_OWNER, sid, peer, route_type=SidecarDeviceRoute)
    route = session_route(_OWNER, sid)
    return route.descriptor if route is not None else None


def build_scope(sid: str, transport: Any):
    """The agent-build scope for sidecar session *sid*: built for its device (``user_device_build_scope``)."""
    return user_device_build_scope(note(sid, transport))


def bind(sid: str, task_id: str, transport: Any):
    """Route the turn's ``device="user"`` calls (task key *task_id*) to the session's device; the
    token goes to :func:`release`."""
    note(sid, transport)
    route = session_route(_OWNER, sid)
    return bind_turn_route(task_id, route) if route is not None and task_id else None


def release(token) -> None:
    unbind_turn_route(token)
