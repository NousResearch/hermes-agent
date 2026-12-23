"""Where a ``device="user"`` call goes: the route protocol, its grants, the environment registry.

A **route** is the gateway's handle on one session's user device (``gateway/user_device_bridge.py``):
its descriptor, whether its connection is live, and one ``device.*`` request round trip. The
``device`` terminal backend reads the route of the environment it builds back by that environment's
(already qualified) key (:func:`route_for_env_key`); the turn and environment bindings, which need
the terminal's key rules, are ``tools.user_device.binding``.
"""
from __future__ import annotations

import contextlib
import contextvars
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional, Protocol


@dataclass(frozen=True)
class MachineShell:
    """One named-machine call: shared SSH environment, caller-specific state."""

    env_task: str
    chain: tuple[str, ...]
    cwd: str
    record_cwd: Callable[[str, str], None]


current_machine_shell: contextvars.ContextVar[Optional[MachineShell]] = contextvars.ContextVar(
    "current_machine_shell", default=None)


def machine_shell_chain(task_id: Optional[str]) -> tuple[str, ...]:
    shell = current_machine_shell.get()
    return shell.chain if shell and shell.env_task == task_id else ()


class DeviceRequestError(Exception):
    """A ``device.*`` request the app refused or could not run (``code`` from the wire: 4403
    refused, 4404 another device, 4500 could not run; 0 when nothing answered). ``outcome_unknown``: the
    request was handed to the connection and no answer came back, so it may have run."""

    def __init__(self, code: int, message: str, *, outcome_unknown: bool = False) -> None:
        self.outcome_unknown = outcome_unknown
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
    withdrawn: bool  # the user turned the setting Off: the session keeps the device, nothing runs on it

    def connected(self) -> bool: ...

    def request(self, method: str, params: dict, *, timeout: float,
                cancelled: Callable[[], bool] = ...) -> dict: ...


# How a ``device.exec`` the app never ran begins (refused, no grant, not connected): never a process's output.
NOT_RUN_PREFIX = "[the user's computer did not run this"
# A ``device.exec`` that was sent and never answered: it may have run.
UNANSWERED_PREFIX = "[no answer from the user's computer; this may have run"
_RENEW_TIMEOUT_S = 600  # an Ask-every-time card waits for the person


def renew_standing_grant(route: DeviceRoute, cancelled: Callable[[], bool] = lambda: False) -> Optional[str]:
    """A fresh grant for work outside any tool call (a background command's polls and kill) once the app forgot
    the last one (a restart, a mode change, an expired once-grant): asked of the app, kept on the route."""
    if route.withdrawn or not route.connected():
        return None
    params = {"device_id": route.descriptor.get("device_id"), "tool": "process_manage",
              "summary": "Keep checking on a background command already running on your computer"}
    try:
        answer = route.request("device.authorize", params, timeout=_RENEW_TIMEOUT_S, cancelled=cancelled)
    except DeviceRequestError:
        return None
    grant = answer.get("grant") if isinstance(answer, dict) and not answer.get("denied") else None
    if grant and answer.get("scope") == "session":
        route.grants.keep_session(grant, answer.get("expires_in_s"))
    elif grant:
        route.grants.keep_for_background(grant)
    return grant


class CallGrant:
    """The grant one ``device="user"`` tool call carries on each ``device.exec`` (set by ``dispatch``). A thread the
    call started (a background command's poller) copies the context, so the call marks it ended: past that,
    work runs on the route's standing grant instead."""

    def __init__(self, grant: str,
                 reauthorize: Optional[Callable[[Callable[[], bool]], Optional[str]]] = None,
                 route: Optional[DeviceRoute] = None, *, owner_task_id: Optional[str] = None) -> None:
        self.owner_task_id = owner_task_id
        self.background_id: Optional[str] = None
        self.grant = grant
        self.active = True
        self.route = route  # what an approval card checks live (approval.boundary._device_availability)
        self._reauthorize = reauthorize

    def current(self) -> Optional[str]:
        return self.grant if self.active else None

    def reauthorize(self, cancelled: Callable[[], bool] = lambda: False) -> Optional[str]:
        """A fresh grant for this call once the app refused its grant as unknown (an app restart): asked once;
        the card is withdrawn when *cancelled* turns true (the command timed out or was stopped)."""
        reauthorize, self._reauthorize = self._reauthorize, None
        if reauthorize is None or not self.active:
            return None
        fresh = reauthorize(cancelled)
        if fresh:
            self.grant = fresh
        return fresh


current_call: contextvars.ContextVar[Optional[CallGrant]] = contextvars.ContextVar("user_device_call", default=None)

#: False while a closing chat cleans up: device work then runs on a grant already held, or not at all.
may_ask_user: contextvars.ContextVar[bool] = contextvars.ContextVar("user_device_may_ask", default=True)


@contextlib.contextmanager
def without_asking_user() -> Iterator[None]:
    token = may_ask_user.set(False)
    try:
        yield
    finally:
        may_ask_user.reset(token)


_registry_lock = threading.Lock()
_env_routes: dict[str, DeviceRoute] = {}


def forget_route(route: DeviceRoute) -> None:
    """Unbind every device environment of *route* (its session closed): its transport is held no longer."""
    with _registry_lock:
        for key in [key for key, bound in _env_routes.items() if bound is route]:
            del _env_routes[key]


def set_env_route(env_key: str, route: DeviceRoute) -> None:
    """Bind the device environment keyed *env_key* (qualified) to *route*."""
    with _registry_lock:
        _env_routes[env_key] = route


def route_for_env_key(env_key: str) -> Optional[DeviceRoute]:
    """The route the device environment keyed *env_key* (already qualified) talks to."""
    with _registry_lock:
        return _env_routes.get(env_key)
