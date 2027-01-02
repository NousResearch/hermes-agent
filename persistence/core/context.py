"""Profile scope for the persistence boundary.

A scope either has a home folder (``local``) or is named by an opaque ``store_key`` alone, and ``profile_dir`` is then ``None``: a host whose agents have no folder answers such scopes from its resolver (``persistence_assembly.set_scope_resolver``). Equality and hashing use ``store_key`` and ``local`` together, so a key that spells a folder never names that folder's store. The key is not a credential and carries no meaning here: nothing parses it.

``ProfileScope`` names the one profile a store handle is bound to: ``PersistenceBackend.open(scope)`` returns that profile's store handle, and no repository verb takes a scope. ``profile_dir`` is the profile's home folder resolved once, when the scope is built, by the ``hermes_constants.hermes_home_key`` rule (``expanduser``, strict ``resolve`` with a lenient fallback for a folder not on disk yet); every path a backend derives for the profile starts from it, so repointing a symlink on the given path later moves no scope already built. ``hermes_home_key`` is that folder's ``normcase`` and a local scope's ``store_key``. ``name`` is a label: it never selects storage and is not part of equality, so two scopes on one folder with different labels are the same scope. A caller working on several profiles opens one handle per profile.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from types import EllipsisType
from typing import Optional

from .errors import StoreScopeRefused

__all__ = ["ProfileScope", "canonical_home_key"]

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
    """The profile a store handle is bound to: its resolved home folder, or ``None`` and the ``store_key`` that names its
    store instead, and a label. ``canonical`` says ``profile_dir`` is a ``_canonical_dir`` answer the caller just got, so
    it is not resolved a second time."""

    profile_dir: Optional[Path]
    name: str
    # dataclasses.replace passes constructor fields back in. Only an opaque key is an input;
    # a local key must be derived again if the caller replaces the folder.
    _folderless_key: str = field(default="", repr=False, kw_only=True)
    _local_key: str = field(init=False, repr=False)

    def __init__(self, profile_dir: Optional[Path], name: str, canonical: bool = False, *,
                 store_key: str | EllipsisType = ..., _folderless_key: str = "") -> None:
        if not name:
            raise ValueError("ProfileScope.name must be non-empty")
        key = _folderless_key if store_key is ... else store_key
        if profile_dir is None:
            if not isinstance(key, str) or not key:
                raise ValueError("a ProfileScope without a profile_dir needs a non-empty string store_key")
        else:
            if not str(profile_dir):
                raise ValueError("ProfileScope.profile_dir must be non-empty")
            if key:
                raise ValueError("a ProfileScope with a profile_dir takes its store_key from that folder")
            if not canonical:
                profile_dir = _canonical_dir(profile_dir)
        object.__setattr__(self, "profile_dir", profile_dir)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "_folderless_key", key)
        object.__setattr__(self, "_local_key", os.path.normcase(str(profile_dir)) if profile_dir is not None else "")

    @property
    def store_key(self) -> str:
        return self._folderless_key or self._local_key

    @property
    def local(self) -> bool:
        """Whether the profile has a home folder on this machine."""
        return self.profile_dir is not None

    @property
    def home(self) -> Path:
        """``profile_dir`` for code that needs a folder; ``StoreScopeRefused`` for a scope without one."""
        if self.profile_dir is None:
            raise StoreScopeRefused("this profile has no home folder")
        return self.profile_dir

    @property
    def hermes_home_key(self) -> str:
        """The key of the profile's home folder; ``StoreScopeRefused`` for a scope without one, so code that keys by home
        never files two folderless stores under one entry or derives a path."""
        if self.local:
            return self.store_key
        raise StoreScopeRefused("this profile has no home folder")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ProfileScope):
            return NotImplemented
        return (self.local, self.store_key) == (other.local, other.store_key)

    def __hash__(self) -> int:
        return hash((self.local, self.store_key))
