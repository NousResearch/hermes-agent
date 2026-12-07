"""Where a ``device="user"`` call goes: the route protocol, grants and the two registries.

A **route** is the gateway's handle on one session's user device (``gateway/user_device_bridge.py``):
its descriptor, whether its connection is live, and one ``device.*`` request round trip. A turn
binds its task key to the route for the turn's length (:func:`bind_turn_route`); a ``device="user"``
call made under that key (or a delegated child aliased to it) finds the route, and the device
environment it runs in is keyed by :func:`device_env_key`, which the ``device`` terminal backend
reads back (:func:`route_for_env_key`) when it builds the environment.

Keys are profile-qualified like the terminal's own (``tools.terminal_tool._qualify_task_key``): one
process serves many profiles, and two profiles' identical task ids never share a route.
"""
from __future__ import annotations

import contextvars
import threading
import time
from typing import Any, Callable, Mapping, Optional, Protocol


class DeviceRequestError(Exception):
    """A ``device.*`` request the app refused or could not run (``code`` from the wire: 4403
    refused, 4404 another device, 4500 could not run; 0 when nothing answered)."""

    def __init__(self, code: int, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


class GrantBook:
    """The grants a route holds past one tool call: the chat's ``session`` grant (reused until it
    expires or the app refuses it) and grants kept for background processes, whose output is read
    after the call that started them returned."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session: Optional[tuple[str, float]] = None
        self._kept: list[str] = []

    def session_grant(self) -> Optional[str]:
        with self._lock:
            if self._session is None or self._session[1] <= time.monotonic():
                self._session = None
                return None
            return self._session[0]

    def keep_session(self, grant: str, expires_in_s: Optional[int]) -> None:
        ttl = float(expires_in_s) if isinstance(expires_in_s, int) and expires_in_s > 0 else 12 * 3600.0
        with self._lock:
            self._session = (grant, time.monotonic() + ttl)

    def keep_for_background(self, grant: str) -> None:
        with self._lock:
            if grant not in self._kept:
                self._kept.append(grant)

    def standing(self) -> Optional[str]:
        """A grant for work outside any tool call (a background process's output poll)."""
        session = self.session_grant()
        with self._lock:
            return session or (self._kept[-1] if self._kept else None)

    def drop(self, grant: Optional[str] = None) -> None:
        """Forget *grant* (the app refused it), or every grant (the user changed the setting)."""
        with self._lock:
            if grant is None or (self._session and self._session[0] == grant):
                self._session = None
            self._kept = [] if grant is None else [g for g in self._kept if g != grant]


class DeviceRoute(Protocol):
    descriptor: dict[str, Any]
    grants: GrantBook

    def connected(self) -> bool: ...

    def request(self, method: str, params: dict, *, timeout: float,
                cancelled: Callable[[], bool] = ...) -> dict: ...


# The grant the current tool call carries on each ``device.exec`` (set by ``dispatch``).
current_grant: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("user_device_grant", default=None)

_lock = threading.Lock()
_turn_routes: dict[str, DeviceRoute] = {}
_env_routes: dict[str, DeviceRoute] = {}


def _qualify(key: str) -> str:
    from tools.terminal_tool import _qualify_task_key
    return _qualify_task_key(key)


def bind_turn_route(task_id: str, route: DeviceRoute) -> tuple:
    """Route *task_id*'s ``device="user"`` calls to *route*; returns the token to unbind with."""
    key = _qualify(str(task_id))
    with _lock:
        _turn_routes[key] = route
    return key, route


def unbind_turn_route(token: Optional[tuple]) -> None:
    """Drop a turn's binding unless a newer turn of the same task already replaced it."""
    if not token:
        return
    key, route = token
    with _lock:
        if _turn_routes.get(key) is route:
            _turn_routes.pop(key, None)


def route_for_task(task_id: Optional[str]) -> Optional[DeviceRoute]:
    """The route bound to *task_id*, else to the parent it is a delegated child of."""
    if not task_id:
        return None
    from tools.terminal_tool import _resolve_container_alias
    with _lock:
        for key in dict.fromkeys((task_id, _resolve_container_alias(task_id))):
            route = _turn_routes.get(_qualify(key))
            if route is not None:
                return route
    return None


def device_env_key(route: DeviceRoute, task_id: str) -> str:
    """The task id a ``device="user"`` call runs under: one device environment per (device,
    chat), its own shell state and cwd, never the agent machine's environment."""
    from tools.terminal_tool import _resolve_container_alias
    return f"user-device:{route.descriptor.get('device_id')}:{_resolve_container_alias(task_id)}"


def register_env_route(env_task_id: str, route: DeviceRoute) -> None:
    with _lock:
        _env_routes[_qualify(env_task_id)] = route


def route_for_env_key(env_key: str) -> Optional[DeviceRoute]:
    """The route the device environment keyed *env_key* (already qualified) talks to."""
    with _lock:
        return _env_routes.get(env_key)
