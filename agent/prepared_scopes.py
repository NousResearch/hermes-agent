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
made it, so tasks the body spawns (drains, watchers) read afresh; it holds that task weakly, and a
task entering its own scope drops the records it inherited, so a chain of follow-ups each spawned
from its predecessor keeps no finished turn (or its secrets) alive. Off the loop nothing changes:
worker threads keep reading the files, which is where that I/O belongs. A Hermes ``.env`` write
(``invalidate_env_file_cache``) or config write (``hermes_cli.config_backend``) retires every record
made before it (:func:`scope_generation`).

*kind* separates the two constructions of a home's scope: ``"profile"`` (a routed profile,
``_profile_runtime_scope``) and ``"launch"`` (the process's own profile with its frozen launch
``TERMINAL_*`` overlay, ``launch_profile_runtime_scope``); they are never interchangeable.
"""
from __future__ import annotations

import asyncio
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Iterator, Literal, Optional

from hermes_cli.profile_env import env_file_generation
from hermes_cli.config_backend import config_write_generation
from hermes_constants import hermes_home_key

ScopeKind = Literal["profile", "launch"]
Generation = tuple[int, int]

# ((kind, home key), scope_generation() when preparing began, weakref to the owning task or None
# (recorded outside a task: matches nothing), (secrets, terminal policy) or None (read the files)).
_PREPARED: ContextVar[tuple[tuple[tuple[str, str], Generation, Optional[weakref.ref], Optional[tuple]], ...]] = ContextVar(
    "prepared_profile_scopes", default=())


def scope_generation() -> Generation:
    """What a prepared scope was built from: the ``.env`` and config write generations. Read it
    BEFORE preparing, so a write racing the preparation retires the record."""
    return env_file_generation(), config_write_generation()


def _current_task() -> Optional[asyncio.Task]:
    try:
        return asyncio.current_task()
    except RuntimeError:  # no running event loop on this thread
        return None


def prepared_for(home: Path | str, kind: ScopeKind = "profile") -> Optional[tuple]:
    """``(secrets, terminal policy)`` the enclosing async body prepared off the loop for *home*, or
    ``None``: off the event loop, in any task but the one that prepared it (a task the body spawns,
    such as a long-lived drain, copies the context but is a separate activity that reads afresh),
    when nothing was prepared for that home and kind, or when a Hermes ``.env`` or config writer ran
    since preparing began."""
    entries = _PREPARED.get()
    if not entries:
        return None
    task = _current_task()
    if task is None:
        return None
    key, generation = (kind, hermes_home_key(home)), scope_generation()
    for entry_key, entry_generation, owner, prepared in reversed(entries):
        if entry_key == key and owner is not None and owner() is task:
            return prepared if entry_generation == generation else None
    return None


@contextmanager
def remember_prepared(home: Path | str, prepared: Optional[tuple], generation: Generation,
                      kind: ScopeKind = "profile") -> Iterator[None]:
    """Make *prepared* (built from :func:`scope_generation` *generation*, read before preparing
    began) what :func:`prepared_for` answers for *home* and *kind* in this task, until the block
    exits; ``None`` hides the older records for them, so a bind reads the files. Records another
    task made (inherited through the context copy) are dropped here: they never match in this
    task, and keeping them would chain every predecessor's snapshot."""
    task = _current_task()
    owner = weakref.ref(task) if task is not None else None
    kept = tuple(e for e in _PREPARED.get() if task is not None and e[2] is not None and e[2]() is task)
    entry = ((kind, hermes_home_key(home)), generation, owner, prepared)
    token = _PREPARED.set((*kept, entry))
    try:
        yield
    finally:
        _PREPARED.reset(token)
