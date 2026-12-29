"""One place that is told when a profile home goes: its agent was removed or switched off, or another gateway has it.

A process that serves many homes remembers things per home: parsed files, settings, plugins and their imported
modules. Whoever remembers says so where the store is defined, with :func:`per_home` (a dict or set whose keys name
the home, or a path in it) or :func:`on_retire` (anything else). Nothing here knows any of them by name.

A home is released only while nothing works in it: work that outlives the removal (a background subagent, a cron job)
finishes with the plugins it started with. ``retire`` is therefore a request; ``release_idle`` carries it out.
Standard library and ``hermes_constants`` only, so every layer can import it.
"""
from __future__ import annotations

import logging
import os
import threading
import time
import weakref
from collections.abc import Callable, Collection, Iterable
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any, ContextManager, Optional, TypeVar

from hermes_constants import _HOME_KEY_CACHE, get_process_hermes_home, hermes_home_key

logger = logging.getLogger(__name__)

_Store = TypeVar("_Store", bound="dict[Any, Any] | set[Any]")
_stores: list[tuple[Any, Optional[ContextManager], Optional[Callable[[Any], object]]]] = []
_handlers: list[Callable[[str], None]] = []
_users: list[Callable[[str], bool]] = []
_agents: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary()
_lock = threading.Lock()  # _agents, _pending and _releasing
_releasing: dict[str, threading.Lock] = {}  # per home: a plugin that hangs while it unloads holds up its own home only
# home key -> (every spelling its keys may use, releases still to do). The second release takes what a request that
# was already under way put back after the first.
_pending: dict[str, tuple[frozenset[str], int]] = {}
_RELEASES = 2


def per_home(store: _Store, lock: Optional[ContextManager] = None,
             dispose: Optional[Callable[[Any], object]] = None) -> _Store:
    """Declare a module-level dict or set whose keys name a home; *lock* guards it where it has one, *dispose* gets
    every value taken out of a dict."""
    _stores.append((store, lock, dispose))
    return store


# A name that led somewhere else in its last life (a link that was repointed) is read anew in the next one.
per_home(_HOME_KEY_CACHE)


def on_retire(handler: Callable[[str], None]) -> Callable[[str], None]:
    """Call ``handler(home key)`` when a home is released."""
    _handlers.append(handler)
    return handler


def in_use_while(user: Callable[[str], bool]) -> Callable[[str], bool]:
    """``user(home key)`` true: work under that home still runs, so nothing of it is released yet."""
    _users.append(user)
    return user


def agent_started(agent: Any) -> None:
    """*agent* works under the current home until :func:`agent_ended` or until it is freed."""
    with _lock:
        _agents[agent] = hermes_home_key()


def agent_ended(agent: Any) -> None:
    with _lock:
        _agents.pop(agent, None)


def in_use(key: str) -> bool:
    with _lock:
        if key in _agents.values():
            return True
    return any(user(key) for user in list(_users))


def retire(home: str | Path) -> None:
    """*home* is no longer served here. The process's own home never retires."""
    key = hermes_home_key(home)
    if key == hermes_home_key(get_process_hermes_home()):
        return
    names = frozenset(os.path.normcase(name) for name in (key, str(home), str(Path(home).absolute())))
    with _lock:
        _pending[key] = (names, _RELEASES)


def release_idle(keep: Collection[str | Path] = ()) -> int:
    """Release every retired home nothing works in; *keep* are the homes served now. Runs plugin code: never call it
    on an event loop."""
    served = {hermes_home_key(home) for home in keep}
    with _lock:
        for key in served & _pending.keys():
            del _pending[key]
        waiting = list(_pending)
    return sum(_release(key) for key in waiting if not in_use(key))


def release_soon(home: str | Path, wait: float = 1.0) -> bool:
    """Release *home* now, waiting up to *wait* seconds for agents that are closing. False leaves it to a later
    ``release_idle``."""
    key = hermes_home_key(home)
    deadline = time.monotonic() + wait
    while in_use(key):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)
    return _release(key)


def renew(home: str | Path) -> None:
    """*home* is about to be served again: whatever is left of its last life goes first, still in use or not (as a
    plugin reload does), so the new agent reads its own files, settings and plugins."""
    _release(hermes_home_key(home), last=True)


def _release(key: str, *, last: bool = False) -> bool:
    with _lock:
        releasing = _releasing.setdefault(key, threading.Lock())
    with releasing:  # also makes a serve wait for a release of its home that is under way
        with _lock:
            entry = _pending.pop(key, None)
            if entry is None:
                return False
            names, left = entry
            if left > 1 and not last:
                _pending[key] = (names, left - 1)
        steps: list[Callable[[], None]] = [partial(handler, key) for handler in list(_handlers)]
        steps.extend(partial(_forget, *store, names) for store in list(_stores))
        for step in steps:
            try:
                step()
            except Exception:  # health: allow BLE001 -- one owner's failure never keeps the others' memory
                logger.warning("Releasing %s left something behind", key, exc_info=True)
    return True


def _forget(store: Any, lock: Optional[ContextManager], dispose: Optional[Callable[[Any], object]],
            names: Iterable[str]) -> None:
    taken = []
    with lock or nullcontext():
        for key in [k for k in list(store) if _names_home(k, names)]:
            if isinstance(store, dict):
                taken.append(store.pop(key, None))
            else:
                store.discard(key)
    for value in taken:
        if dispose is not None and value is not None:
            dispose(value)


def _names_home(key: Any, names: Iterable[str]) -> bool:
    if isinstance(key, (tuple, frozenset)):
        return any(_names_home(part, names) for part in key)
    if not isinstance(key, (str, os.PathLike)):
        return False
    text = os.path.normcase(os.fspath(key))
    return isinstance(text, str) and any(text == name or text.startswith(name + os.sep) for name in names)
