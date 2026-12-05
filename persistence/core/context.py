"""Profile scope for the persistence boundary.

``ProfileScope`` names the one profile a store handle is bound to: ``PersistenceBackend.open(scope)`` returns that profile's store handle, and no repository verb takes a scope. ``profile_dir`` is the profile's home folder resolved once, when the scope is built, by the ``hermes_constants.hermes_home_key`` rule (``expanduser``, strict ``resolve`` with a lenient fallback for a folder not on disk yet); every path a backend derives for the profile starts from it, so repointing a symlink on the given path later moves no scope already built. ``hermes_home_key`` is that folder's ``normcase``, and equality and hashing use that key only. ``name`` is a label: it never selects storage and is not part of equality, so two scopes on one folder with different labels are the same scope. A caller working on several profiles opens one handle per profile.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["ProfileScope", "canonical_dir", "canonical_home_key"]

# Resolved folders by absolute path text, each with the (st_dev, st_ino) the path led to when it was
# resolved. The gateway builds scopes many times per turn and a resolve costs an lstat per path
# component; a remembered answer is reused only while the path still leads to that same directory
# (one stat; a second for a path that is not its own canonical form, to check the remembered target
# still is that directory), so a scope built after a symlink on the path is repointed names the new
# target. A folder not on disk is never remembered. The one answer that can differ from a fresh
# resolve: a directory that kept its identity and its old spelling but gained a new canonical one
# (a parent moved and linked back to where it was) keeps the remembered spelling, as built scopes do.
_RESOLVED: dict[str, tuple[Path, int, int]] = {}
_RESOLVED_MAX = 1024
_RESOLVED_LOCK = threading.Lock()


def canonical_dir(path: Path) -> Path:
    """*path*'s folder by the ``hermes_constants.hermes_home_key`` rule: ``expanduser``, strict ``resolve`` with a
    lenient fallback for a folder not on disk yet. Re-checked against the disk on every call (see ``_RESOLVED``)."""
    expanded = Path(path).expanduser()
    key = os.fspath(expanded)
    try:
        st = os.stat(key) if os.path.isabs(key) else None
    except (OSError, ValueError):
        st = None
    if st is None:
        return _resolve(expanded)
    hit = _RESOLVED.get(key)
    if hit is not None and hit[1:] == (st.st_dev, st.st_ino):
        if os.fspath(hit[0]) == key:
            return hit[0]
        try:
            if os.path.samestat(os.stat(hit[0]), st):
                return hit[0]
        except OSError:
            pass
    resolved = _resolve(expanded)
    try:
        # Remember it only if the path did not move while it was resolved.
        if not os.path.samestat(os.stat(resolved), st):
            return resolved
    except OSError:
        return resolved
    with _RESOLVED_LOCK:
        if len(_RESOLVED) >= _RESOLVED_MAX:
            _RESOLVED.clear()
        _RESOLVED[key] = (resolved, st.st_dev, st.st_ino)
    return resolved


def _resolve(expanded: Path) -> Path:
    try:
        return expanded.resolve(strict=True)
    except OSError:
        return expanded.resolve(strict=False)


def canonical_home_key(path: Path) -> str:
    """The canonical store key of a profile home: the ``hermes_constants.hermes_home_key`` rule, re-checked on every
    call (that function's memo never is)."""
    return os.path.normcase(str(canonical_dir(path)))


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
        object.__setattr__(self, "profile_dir", canonical_dir(self.profile_dir))
        object.__setattr__(self, "hermes_home_key", os.path.normcase(str(self.profile_dir)))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ProfileScope):
            return NotImplemented
        return self.hermes_home_key == other.hermes_home_key

    def __hash__(self) -> int:
        return hash(self.hermes_home_key)
