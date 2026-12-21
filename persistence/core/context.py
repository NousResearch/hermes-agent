"""Profile scope for the persistence boundary.

``ProfileScope`` names the one profile a store handle is bound to: ``PersistenceBackend.open(scope)`` returns that profile's store handle, and no repository verb takes a scope. ``profile_dir`` is the profile's home folder resolved once, when the scope is built, by the ``hermes_constants.hermes_home_key`` rule (``expanduser``, strict ``resolve`` with a lenient fallback for a folder not on disk yet); every path a backend derives for the profile starts from it, so repointing a symlink on the given path later moves no scope already built. ``hermes_home_key`` is that folder's ``normcase``, and equality and hashing use that key only. ``name`` is a label: it never selects storage and is not part of equality, so two scopes on one folder with different labels are the same scope. A caller working on several profiles opens one handle per profile.
"""

from __future__ import annotations

import functools
import os
import stat
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TypeVar

__all__ = ["FOREGROUND_TURN", "ProfileScope", "canonical_home_key", "foreground", "foreground_write"]

T = TypeVar("T")

#: The turn a person is waiting on for its first model reply (``agent.stream_diag.TurnTrace``, its trace).
#: Writes made in its context (its setup, its user message) are foreground: a store serves them before
#: queued background writes, while the bound object's ``awaiting_reply`` is true. Unset (timers, token
#: flushes, a turn's tool loop after its first output, subagents) is background.
FOREGROUND_TURN: ContextVar[Any] = ContextVar("persistence_foreground_turn", default=None)
_FOREGROUND_CALL: ContextVar[bool] = ContextVar("persistence_foreground_call", default=False)


def foreground_write() -> bool:
    """Whether a write made here sits on a person's wait for a first model reply."""
    return _FOREGROUND_CALL.get() or bool(getattr(FOREGROUND_TURN.get(), "awaiting_reply", False))


def foreground(write: Callable[..., T]) -> Callable[..., T]:
    """``write`` as a foreground write, for one a person waits on before any turn exists (the chat they
    are opening, the message they just sent). Binds only for the call, so a worker thread keeps nothing."""
    @functools.wraps(write)
    def run(*args: Any, **kwargs: Any) -> T:
        token = _FOREGROUND_CALL.set(True)
        try:
            return write(*args, **kwargs)
        finally:
            _FOREGROUND_CALL.reset(token)
    return run


#: ``abspath`` -> (``(st_dev, st_ino)`` the path led to, resolved). The change watcher builds scopes for
#: the same homes every 0.5 s and ``resolve`` stats every component (11 % of an idle Windows gateway,
#: #168783). A remembered answer is reused only while ``os.stat`` of the path (links followed, so a link
#: anywhere along it, the path itself or a parent or a link inside its target, counts) still lands on that
#: directory, and while the remembered spelling is still that directory's canonical spelling: no
#: component of it, the folder or any parent, is a link or junction now (a profile folder renamed with a
#: compatibility link left at its old name keeps its identity but not its spelling). A missing path, or a
#: filesystem reporting no file id (``st_ino == 0``), is never cached. (Shape from #164754 by @jackgraziano.)
_resolve_cache: dict[str, tuple[tuple, Path]] = {}
_REPARSE_POINT = 0x400  # FILE_ATTRIBUTE_REPARSE_POINT: Windows symlinks, junctions and mount points


def _still_canonical(spelled: Path, identity: tuple) -> bool:
    """Whether the remembered *spelled* answer is still what ``resolve`` would give for a path landing on
    *identity*: it is that directory, and no component of it is a link or junction now. One ``lstat`` per
    component, never a resolve."""
    for depth, part in enumerate((spelled, *spelled.parents)):
        try:
            st = os.lstat(part)
        except (OSError, ValueError):
            return False
        if stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & _REPARSE_POINT:
            return False
        if depth == 0 and (st.st_dev, st.st_ino) != identity:
            return False
    return True


def _resolve(expanded: Path) -> Path:
    try:
        return expanded.resolve(strict=True)
    except OSError:
        return expanded.resolve(strict=False)


def _canonical_dir(path: Path) -> Path:
    expanded = Path(path).expanduser()
    key = os.path.normcase(os.path.abspath(expanded))
    try:
        st = os.stat(expanded)
    except (OSError, ValueError):
        return _resolve(expanded)
    if not st.st_ino:
        return _resolve(expanded)
    identity = (st.st_dev, st.st_ino)
    hit = _resolve_cache.get(key)
    if hit is not None and hit[0] == identity:
        if _still_canonical(hit[1], identity):
            return hit[1]
    resolved = _resolve(expanded)
    try:
        if not os.path.samestat(os.stat(resolved), st):  # moved while resolving: answer, don't remember
            return resolved
    except OSError:
        return resolved
    if len(_resolve_cache) >= 1024:
        _resolve_cache.clear()
    _resolve_cache[key] = (identity, resolved)
    return resolved


def canonical_home_key(path: Path) -> str:
    """The canonical store key of a profile home: the ``hermes_constants.hermes_home_key`` rule without its memo."""
    return os.path.normcase(str(_canonical_dir(path)))


@dataclass(frozen=True, slots=True, eq=False)
class ProfileScope:
    """The profile a store handle is bound to: its resolved home folder and a label."""

    profile_dir: Path
    name: str = field(compare=False)
    hermes_home_key: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not str(self.profile_dir):
            raise ValueError("ProfileScope.profile_dir must be non-empty")
        if not self.name:
            raise ValueError("ProfileScope.name must be non-empty")
        object.__setattr__(self, "profile_dir", _canonical_dir(self.profile_dir))
        object.__setattr__(self, "hermes_home_key", os.path.normcase(str(self.profile_dir)))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ProfileScope):
            return NotImplemented
        return self.hermes_home_key == other.hermes_home_key

    def __hash__(self) -> int:
        return hash(self.hermes_home_key)
