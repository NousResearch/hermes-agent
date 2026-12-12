"""Profile scope for the persistence boundary.

``ProfileScope`` names the one profile a store handle is bound to: ``PersistenceBackend.open(scope)`` returns that profile's store handle, and no repository verb takes a scope. ``profile_dir`` is the profile's home folder resolved once, when the scope is built, by the ``hermes_constants.hermes_home_key`` rule (``expanduser``, strict ``resolve`` with a lenient fallback for a folder not on disk yet); every path a backend derives for the profile starts from it, so repointing a symlink on the given path later moves no scope already built. ``hermes_home_key`` is that folder's ``normcase``, and equality and hashing use that key only. ``name`` is a label: it never selects storage and is not part of equality, so two scopes on one folder with different labels are the same scope. A caller working on several profiles opens one handle per profile.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["ProfileScope", "canonical_home_key"]

#: How long a resolved profile home is reused. ``Path.resolve`` walks and stats every path
#: component: a warm build of one scope measured 0.118 ms here, and the change watcher builds a
#: scope per signature per 0.5 s tick, so the same folder was resolved hundreds of times a tick.
#: The entry is reused only while the path's own ``lstat`` signature still matches, so a repointed
#: symlink is seen at once; the TTL is a bound on the entry, not a delay on the answer (#168783).
_RESOLVE_TTL_S = 60.0
_RESOLVE_CACHE_MAX = 1024
#: key -> (expiry, resolved, lstat signature of the path as given)
_resolve_cache: dict[str, tuple[float, Path, tuple | None]] = {}


def _lstat_signature(path: Path) -> tuple | None:
    """Identity and change stamp of ``path`` itself, without following a symlink.

    A repointed symlink keeps its target's signature but always changes its own mtime, so this
    is enough to notice the case ``ProfileScope`` is contracted to honour: a scope built through
    the link after the repoint names the new target.
    """
    try:
        st = os.lstat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)


def _canonical_dir(path: Path) -> Path:
    expanded = Path(path).expanduser()
    # Absolute, so a relative home is not cached against whatever the cwd was at the time;
    # normcase so two spellings of one folder on Windows share an entry instead of resolving
    # twice. Neither changes the value: ``resolve`` owns the answer.
    key = os.path.normcase(os.path.abspath(expanded))
    now = time.monotonic()
    signature = _lstat_signature(expanded)
    hit = _resolve_cache.get(key)
    if hit is not None and hit[0] > now and hit[2] == signature:
        return hit[1]
    try:
        resolved = expanded.resolve(strict=True)
    except OSError:
        resolved = expanded.resolve(strict=False)
    if len(_resolve_cache) >= _RESOLVE_CACHE_MAX:
        _resolve_cache.clear()
    _resolve_cache[key] = (now + _RESOLVE_TTL_S, resolved, signature)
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
