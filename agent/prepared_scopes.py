"""Profile scopes an async body already prepared off the event loop, for its synchronous re-entries.

Entering a profile's scope reads its ``.env`` (secrets) and ``config.yaml`` + ``.env`` (terminal
policy). The async seams (``gateway.run._async_profile_runtime_scope``,
``tui_gateway.launch_profile_policy.async_launch_profile_scope_if_multiplexed``) do those reads in a
worker thread, but one inbound message or turn re-enters the same scope many times from synchronous
helpers (authorization, media delivery, the agent-run wrapper) that cannot await one. On a slow or
AV-scanned disk each of those inline reads held the loop until the liveness watchdog exited the
gateway with 75 (#153063).

So a seam records what it prepared for the body it runs (:func:`remember_prepared`), and a synchronous
bind of the same home and kind entered ON the event loop inside that body binds the record
(:func:`prepared_for`) instead of reading the files again. A record is honoured only in the task that
made it, so tasks the body spawns (drains, watchers) read afresh. Off the loop nothing changes: worker
threads keep reading the files, which is where that I/O belongs. A Hermes ``.env`` write
(``invalidate_env_file_cache``) retires every record made before it.

*kind* separates the two constructions of a home's scope: ``"profile"`` (a routed profile,
``_profile_runtime_scope``) and ``"launch"`` (the process's own profile with its frozen launch
``TERMINAL_*`` overlay, ``launch_profile_runtime_scope``); they are never interchangeable.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Iterator, Literal, Optional

from agent.secret_scope import env_file_generation
from hermes_constants import hermes_home_key

ScopeKind = Literal["profile", "launch"]

# ((kind, home key), .env invalidation generation when preparing began, owning task, (secrets, terminal policy)).
_PREPARED: ContextVar[tuple[tuple[tuple[str, str], int, object, tuple], ...]] = ContextVar(
    "prepared_profile_scopes", default=())
_NO_TASK = object()  # recorded outside any task: matches nothing


def _current_task() -> object:
    try:
        return asyncio.current_task() or _NO_TASK
    except RuntimeError:  # no running event loop on this thread
        return None


def prepared_for(home: Path | str, kind: ScopeKind = "profile") -> Optional[tuple]:
    """``(secrets, terminal policy)`` the enclosing async body prepared off the loop for *home*, or
    ``None``: off the event loop, in any task but the one that prepared it (a task the body spawns,
    such as a long-lived drain, copies the context but is a separate activity that reads afresh),
    when nothing was prepared for that home and kind, or when a Hermes ``.env`` writer invalidated
    the memo since preparing began."""
    entries = _PREPARED.get()
    if not entries:
        return None
    task = _current_task()
    if task is None or task is _NO_TASK:
        return None
    key, generation = (kind, hermes_home_key(home)), env_file_generation()
    for entry_key, entry_generation, entry_task, prepared in reversed(entries):
        if entry_key == key and entry_task is task:
            return prepared if entry_generation == generation else None
    return None


@contextmanager
def remember_prepared(home: Path | str, prepared: tuple, generation: int,
                      kind: ScopeKind = "profile") -> Iterator[None]:
    """Make *prepared* (built from ``.env`` generation *generation*, read before preparing began)
    what :func:`prepared_for` answers for *home* and *kind* in this task, until the block exits."""
    entry = ((kind, hermes_home_key(home)), generation, _current_task() or _NO_TASK, prepared)
    token = _PREPARED.set((*_PREPARED.get(), entry))
    try:
        yield
    finally:
        _PREPARED.reset(token)
