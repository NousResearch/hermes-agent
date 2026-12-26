"""Which route a task's ``device="user"`` call reaches, and the device task key it runs under.

A turn binds its task key to its session's route for the turn's length (:func:`bind_turn_route`); a
call made under that key, or by a delegated child aliased to it, finds the route
(:func:`route_for_task`) and runs under :func:`device_env_key`, whose environment the ``device``
backend builds from the route registered for it (:func:`register_env_route`).

Keys are profile-qualified like the terminal's own (``tools.terminal_tool._qualify_task_key``): one
process serves many profiles, and two profiles' identical task ids never share a route.
"""
from __future__ import annotations

import contextlib
import contextvars
import threading
from typing import Callable, Iterator, Optional

from terminal_backends.environment import shell_state_scope
from tools.terminal_tool import (
    _qualify_task_key, _resolve_container_alias, _shell_state_chain, get_session_cwd,
    record_session_cwd,
)
from tools.user_device.routes import DeviceRoute, MachineShell, current_machine_shell, route_for_env_key, set_env_route

_lock = threading.Lock()
_turn_routes: dict[str, DeviceRoute] = {}
_process_owner: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("device_process_owner", default=None)
_machine_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("device_machine_id", default=None)


def current_process_owner() -> Optional[str]:
    """Original caller task id when device dispatch swapped ``task_id`` to a device env key."""
    return _process_owner.get()


def current_machine_id() -> Optional[str]:
    """Active SSH machine id when a tool call is dispatched with ``device="<id>"``."""
    return _machine_id.get()


@contextlib.contextmanager
def bind_process_owner(owner_task_id: Optional[str], *, machine_id: Optional[str] = None) -> Iterator[None]:
    """Preserve *owner_task_id* (and active *machine_id*) while ``task_id`` is swapped to a device env key."""
    owner_tok = _process_owner.set(str(owner_task_id)) if owner_task_id else None
    machine_tok = _machine_id.set(str(machine_id)) if machine_id else None
    try:
        yield
    finally:
        if machine_tok is not None:
            _machine_id.reset(machine_tok)
        if owner_tok is not None:
            _process_owner.reset(owner_tok)


_protected: dict[str, dict[str, str]] = {}  # device env key -> protected-file handle -> path on the user's computer


def add_protected_handle(env_task: str, handle: str, path: str) -> None:
    """Record *handle* for *env_task*'s chat; from now on that chat is :func:`chat_locked`."""
    with _lock:
        _protected.setdefault(env_task, {})[handle] = path


def protected_handle_path(env_task: str, handle: str) -> Optional[str]:
    with _lock:
        return _protected.get(env_task, {}).get(handle)


def chat_locked(env_task: str) -> bool:
    """True once *env_task*'s chat opened a protected file: its raw ``device="user"`` calls are refused."""
    with _lock:
        return bool(_protected.get(env_task))


def bind_turn_route(task_id: str, route: DeviceRoute) -> tuple:
    """Route *task_id*'s ``device="user"`` calls to *route*; returns the token to unbind with."""
    key = _qualify_task_key(str(task_id))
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
    keys = [_qualify_task_key(key) for key in dict.fromkeys((task_id, _resolve_container_alias(task_id)))]
    with _lock:
        return next((_turn_routes[key] for key in keys if key in _turn_routes), None)


def device_env_key(route: DeviceRoute, task_id: str) -> str:
    """The task id a ``device="user"`` call runs under: one device environment per (device,
    chat), its own shell state and cwd, never the agent machine's environment."""
    return f"user-device:{route.descriptor.get('device_id')}:{_resolve_container_alias(task_id)}"


def ssh_machine_env_key(machine_id: str, task_id: str) -> str:
    """Isolated terminal/file environment key for ``(machine, chat)``."""
    return f"ssh-machine:{machine_id}:{_resolve_container_alias(task_id)}"


def ssh_machine_shell_chain(env_task: str, owner: str, overrides: dict) -> tuple[str, ...]:
    """Seed the caller's remote cwd once, under the machine bind lock, from its nearest ancestor."""
    chain = tuple(f"ssh-child:{len(env_task)}:{env_task}:{task}" for task in _shell_state_chain(owner))
    if chain and get_session_cwd(chain[0]) is None:
        for ancestor in (*chain[1:], env_task):
            if cwd := get_session_cwd(ancestor):
                record_session_cwd(chain[0], cwd)
                overrides.setdefault("ssh_child_cwds", set()).add(chain[0])
                break
    return chain


@contextlib.contextmanager
def bind_machine_shell(
    env_task: str, chain: tuple[str, ...], record_cwd: Callable[[str, str], None],
) -> Iterator[None]:
    # File tools execute on the backend directly; terminal_tool also looks up the chain by task.
    cwd = get_session_cwd(chain[0] if chain else env_task) or "~"
    token = current_machine_shell.set(MachineShell(env_task, chain, cwd, record_cwd))
    try:
        with shell_state_scope(chain):
            yield
    finally:
        current_machine_shell.reset(token)


def register_env_route(env_task_id: str, route: DeviceRoute) -> None:
    set_env_route(_qualify_task_key(env_task_id), route)


def env_route_for_task(task_id: Optional[str]) -> Optional[DeviceRoute]:
    """The route of a device task key (the task id a ``device="user"`` call runs under), else None."""
    return route_for_env_key(_qualify_task_key(task_id)) if task_id else None


def device_task_for(task_id) -> Optional[str]:
    """*task_id* when it is a ``device="user"`` call's device task key (the dispatch swapped it in), else None."""
    task = str(task_id or "")
    return task if task and env_route_for_task(task) is not None else None
