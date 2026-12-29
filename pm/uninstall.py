"""Take away what PM put under a data root when the checkout that used it is uninstalled.

A checkout's own state is ``installs/<key>``. The tool store, the package caches and the side
environments are shared by every install under the data root, so they go only once no other install is left there.
Deleting too much is worse than leaving files behind: only entries PM names itself are removed,
links are never followed, and anything that cannot be judged stays, with a note saying why.

:func:`plan_removal` reads only and must run while the checkout still exists: it loads every module
:func:`remove` needs, because the checkout is deleted in between.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import time
import uuid

from hermes_cli.runtime_state import leased_by_others
from hermes_constants import get_default_hermes_root
from pm.defaults import RETIRED_DEFAULTS
from pm.environments import install_key, store_root
from pm.filesystem import is_junction, lock_path, long_root, remove_tree
from pm.install_states import _install_lock, _is_orphan, _remove_contents, _unlink_locks
from pm.operations import _reclaim, _selection
from pm.package import InstallError
from pm.registry import all_packages, get_package
from pm.store import ALL_TARGETS

_STATE = re.compile(r"[0-9a-f]{16}")
_GENERATION = re.compile(r"gen-[0-9a-f]{32}")
_POOL = re.compile(r"(\.trash-)?gen-[0-9a-f]{32}(\.lease|\.lock|-[0-9a-f]{8})?")
_SIDE_ENVIRONMENT = re.compile(r"active\.json|\.install\.lock|" + _POOL.pattern)
_UV_CACHE = re.compile(
    r"[a-z]+(-[a-z]+)*-v\d+|CACHEDIR\.TAG|\.git|\.gitignore|\.lock|\.tmp[A-Za-z0-9]{6}"
    r"|\.seeded|\.seeded-sdists|\.seed-(marker-)?[a-z0-9_]{8}|\.reclaim-[0-9a-f]{32}")
_PNPM_CACHE = re.compile(r"store|cache|state|\.reclaim-[0-9a-f]{32}")
_PARTIALS = re.compile(r"\.locks|[0-9a-f]{64}\.(part|ranges)|\.reclaim-[0-9a-f]{32}")
_STORE_FILES = (r"facts\.(json|corrupt)|\.install\.lock|\.publish-[a-z0-9_]{8}|fetch-[0-9a-f]{64}"
                r"|\.(staging|reclaim|displaced|previous)-.+")
_STORE_LOCK_SECONDS = 5.0
# A background installer the last launch started exits soon after its checkout is gone.
_LEASE_WAIT_SECONDS = 15.0


class _InUse(Exception):
    """Another process needs an install state, so the shared folders stay with it."""


@dataclass(frozen=True)
class RuntimeRemoval:
    root: Path
    project_root: Path
    remove: tuple[Path, ...]
    keep: tuple[str, ...]


@dataclass(frozen=True)
class _Folder:
    """A shared folder and the names PM gives its entries; every other entry is the user's."""

    path: Path
    owned: re.Pattern[str]

    def entries(self) -> tuple[list[Path], list[Path]]:
        """The entries PM made, and the rest. A link is never PM's."""
        ours, rest = [], []
        for child in sorted(self.path.iterdir()):
            (ours if self.owned.fullmatch(child.name) and not _is_link(child) else rest).append(child)
        return ours, rest


def _is_link(path: Path) -> bool:
    return path.is_symlink() or is_junction(path)


def _behind_link(path: Path, root: Path) -> Path | None:
    """The first link between *root* and *path*, itself included."""
    steps = [path, *path.parents]
    return next((step for step in reversed(steps[:steps.index(root)]) if _is_link(step)), None)


def _store_entries() -> re.Pattern[str]:
    """Entry names as the packages themselves spell them, whatever the version."""
    names = {get_package(name).store_entry("@", target) for name in all_packages() for target in ALL_TARGETS}
    names |= {f"{name}-@-{target}" for name in RETIRED_DEFAULTS for target in ALL_TARGETS}
    return re.compile("|".join([_STORE_FILES, *(re.escape(name).replace("@", r"\d.*") for name in sorted(names))]))


def _shared_folders(root: Path) -> Iterator[_Folder]:
    yield _Folder(root / "tools", _store_entries())
    yield _Folder(root / "cache" / "uv", _UV_CACHE)
    yield _Folder(root / "cache" / "pnpm", _PNPM_CACHE)
    yield _Folder(root / "cache" / "partials", _PARTIALS)
    yield _Folder(root / "installs" / "test-environments", _POOL)
    environments = root / "environments"
    if environments.is_dir() and not _is_link(environments):
        for environment in sorted(environments.iterdir()):
            with contextlib.suppress(InstallError, OSError):
                if _selection(environment):
                    yield _Folder(environment, _SIDE_ENVIRONMENT)


def _states(root: Path, project_root: Path) -> tuple[list[Path], list[str]]:
    """The install states that go with *project_root*, and why others keep the shared folders.

    Going with it: its own state, those of worktrees inside it, and those of checkouts provably
    deleted already. Every launch leaves a state folder, a Desktop bundle's too, so one that is not
    provably ours or dead counts as an install in use.
    """
    installs = root / "installs"
    going: list[Path] = []
    users: list[str] = []
    if link := _behind_link(installs, root):
        return [], [f"{link} is a link"]
    if not installs.is_dir():
        return [], []
    own = install_key(project_root)
    for state in sorted(installs.iterdir()):
        if not _STATE.fullmatch(state.name):
            continue
        if _is_link(state):
            users.append(f"{state} is a link")
            continue
        try:
            recorded = (state / "inputs" / ".project-root").read_text(encoding="utf-8-sig").strip()
        except (FileNotFoundError, UnicodeDecodeError):
            recorded = ""
        if state.name == own or (recorded and Path(recorded).is_relative_to(project_root)):
            going.append(state)
        elif not recorded:
            users.append(f"{state} does not say which install it belongs to")
        elif _is_orphan(state, root, None):
            going.append(state)
        else:
            users.append(f"another Hermes install may use them: {recorded}")
    return going, users


def plan_removal(project_root: Path, home: Path) -> RuntimeRemoval:
    """What uninstalling *project_root* takes from the data root of *home*. Changes nothing."""
    root = get_default_hermes_root(home=home).resolve()
    project_root = Path(project_root).resolve()
    remove: list[Path] = []
    keep: list[str] = []
    try:
        remove, users = _states(root, project_root)
        for folder in _shared_folders(root):
            if not folder.path.is_dir():
                continue
            if link := _behind_link(folder.path, root):
                keep.append(f"{folder.path}: {link} is a link")
            elif users:
                keep.append(f"{folder.path}: {users[0]}")
            else:
                ours, rest = folder.entries()
                remove += [folder.path] if ours else []
                keep += [f"{entry}: not created by Hermes" for entry in rest]
        store = store_root(project_root)
        if store.is_dir() and not store.is_relative_to(root) and not store.is_relative_to(project_root):
            keep.append(f"{store}: this tool folder is outside {root}")
    except (OSError, RuntimeError) as exc:
        return RuntimeRemoval(root, project_root, (), (f"{root}: could not check downloaded tools ({exc})",))
    return RuntimeRemoval(root, project_root, tuple(remove), tuple(keep))


def _in_use(state: Path) -> bool:
    """Whether another process still runs on one of the state's environments, after a short wait."""
    deadline = time.monotonic() + _LEASE_WAIT_SECONDS
    while any(leased_by_others(generation)
              for generations in (state / "environments", state / "pm-runtime" / "generations")
              if generations.is_dir() for generation in generations.iterdir() if generation.is_dir()):
        if time.monotonic() >= deadline:
            return True
        time.sleep(0.25)
    return False


def _remove_state(state: Path) -> str | None:
    """Remove one install state; the reason when files stay. Raises :class:`_InUse` if it is not free.

    Windows keeps files this process itself has open, its own lease for one. Those hold nobody up.
    """
    if _in_use(state):
        raise _InUse("a running Hermes process still uses it")
    with _install_lock(state) as locked:
        if not locked:
            raise _InUse("another Hermes process is changing it")
        if _in_use(state):  # a launch takes its lease under this lock
            raise _InUse("a running Hermes process still uses it")
        # First: a selection that outlived part of its environment would stop a later reinstall.
        (state / "facts.json").unlink(missing_ok=True)
        emptied = _remove_contents(state)
        if emptied:
            shutil.rmtree(long_root(state / "inputs"), ignore_errors=True)
        if os.name != "nt":
            _unlink_locks(state)
    if os.name == "nt":
        _unlink_locks(state)
    with contextlib.suppress(OSError):
        state.rmdir()
    return "a few files were still open; you can delete it once Hermes has exited" if state.exists() else None


def _remove_entry(entry: Path) -> str | None:
    """Remove one shared entry whole, or leave it whole; the reason when files stay.

    A tree is renamed first: half a tool under its own name could pass for an installed one.
    Windows allows that for a running program too, and PM clears ``.reclaim-*`` trees later.
    """
    try:
        if _GENERATION.fullmatch(entry.name):
            _reclaim(entry)  # leaves one a running process holds
            return "a running process still uses it" if entry.exists() else None
        if not entry.is_dir():
            entry.unlink(missing_ok=True)
            return None
        aside = entry if entry.name.startswith(".reclaim-") else entry.with_name(f".reclaim-{uuid.uuid4().hex}")
        if aside != entry:
            entry.rename(aside)
    except OSError as exc:
        return f"could not be removed ({exc.strerror or exc})"
    try:
        remove_tree(aside)
    except OSError:
        shutil.rmtree(long_root(aside), ignore_errors=True)
        if aside.exists():
            return f"still in use; you can delete {aside} once Hermes has exited"
    return None


def _remove_folder(folder: _Folder, held_lock: Path) -> list[str]:
    ours, _ = folder.entries()
    trees = [entry for entry in ours if entry.is_dir()]
    kept = [f"{entry}: {reason}" for entry in trees if (reason := _remove_entry(entry))]
    if not any(entry.exists() for entry in trees if not entry.name.startswith(".reclaim-")):
        # The records go only once nothing they describe is left.
        # Listed again: reclaiming an environment leaves a lease file.
        records = [entry for entry in folder.entries()[0] if not entry.is_dir()
                   and not (os.name == "nt" and entry == held_lock)]  # Windows: once it is released
        kept += [f"{entry}: {reason}" for entry in records if (reason := _remove_entry(entry))]
    with contextlib.suppress(OSError):
        folder.path.rmdir()
    return kept


@contextlib.contextmanager
def _store_lock(store: Path) -> Iterator[bool]:
    """Hold the store's install lock; False when another PM operation keeps it."""
    if not store.is_dir() or _is_link(store):  # a linked store is neither written to nor removed
        yield True
        return
    fd = lock_path(store / ".install.lock", timeout=_STORE_LOCK_SECONDS)
    try:
        yield fd is not None
    finally:
        if fd is not None:
            os.close(fd)


def remove(plan: RuntimeRemoval) -> tuple[list[Path], list[str]]:
    """Carry out *plan*; returns what it emptied or removed and a note for everything that stays.

    The shared folders are judged again under the store lock, since an install may have started
    since the plan was made.
    """
    root = plan.root
    kept = list(plan.keep)
    removed: list[Path] = []
    planned = set(plan.remove)
    cleared: set[Path] = set()
    held = False
    for state in [path for path in plan.remove if path.parent == root / "installs" and _STATE.fullmatch(path.name)]:
        planned.discard(state)
        try:
            reason = _remove_state(state) if state.exists() else None
        except _InUse as exc:
            kept.append(f"{state}: {exc}")
            held = True
            continue
        cleared.add(state)
        if reason:
            kept.append(f"{state}: {reason}")
        else:
            removed.append(state)
    folders = [folder for folder in _shared_folders(root) if folder.path in planned]
    store_lock = root / "tools" / ".install.lock"
    with _store_lock(store_lock.parent) as locked:
        going, users = _states(root, plan.project_root)
        back = [state for state in going if state not in cleared or (state / "facts.json").exists()]
        for folder in folders:
            if held or back or users or not locked:
                reason = users[0] if users else "a running Hermes process may still use it"
                kept.append(f"{folder.path}: {reason}")
            elif not _behind_link(folder.path, root):
                stuck = _remove_folder(folder, store_lock)
                kept += stuck
                removed += [] if stuck else [folder.path]
    if os.name == "nt" and store_lock.parent in removed:
        with contextlib.suppress(OSError):  # an install that already waits for it keeps it
            store_lock.unlink()
            store_lock.parent.rmdir()
    for parent in ("installs", "environments"):
        with contextlib.suppress(OSError):
            if not _is_link(root / parent):
                (root / parent).rmdir()
    return removed, kept
