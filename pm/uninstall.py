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
from dataclasses import dataclass, replace
import json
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
_ASIDE = r"\.reclaim-[0-9a-f]{32}"
_POOL = re.compile(r"(\.trash-)?gen-[0-9a-f]{32}(\.lease|\.lock|-[0-9a-f]{8})?")
_SIDE_ENVIRONMENT = re.compile(r"active\.json|\.install\.lock|" + _POOL.pattern)
_UV_CACHE = re.compile(
    r"(archive|binaries|builds|environments|flat-index|git|interpreter|python|sdists|simple|wheels)-v\d+"
    r"|CACHEDIR\.TAG|\.gitignore|\.lock|\.tmp[A-Za-z0-9]{6}|\.seeded|\.seeded-sdists"
    r"|\.seed-(marker-)?[a-z0-9_]{8}|\.seed-link-[0-9a-f]{32}|" + _ASIDE)
_PNPM_CACHE = re.compile(r"store|cache|state|" + _ASIDE)
_PARTIALS = re.compile(r"\.locks|[0-9a-f]{64}\.(part|ranges)|" + _ASIDE)
_VERSION = r"b?\d+(\.\d+)*(\+[0-9a-z]+)?"
_STORE_SCRATCH = (r"facts\.(json|corrupt)|\.install\.lock|\.publish-[a-z0-9_]{8}|fetch-[0-9a-f]{64}"
                  r"|\.staging-([a-z0-9_]{8}|git-bootstrap-\d+)|\.displaced-[0-9a-f]{32}|" + _ASIDE)
# What PM opens, prunes or unlinks inside an install state, shallowest first. rmtree never follows a link.
_STATE_PATHS = ("*", "locks/*", "leases/*", "leases/*/*", "environments/*", "environments/*/.leases",
                "pm-runtime/*", "pm-runtime/generations/*", "pm-runtime/generations/*/.leases")
_STORE_LOCK_SECONDS = 5.0
# A background installer the last launch started exits soon after its checkout is gone.
_LEASE_WAIT_SECONDS = 15.0


class _Stays(Exception):
    """Why an install state stays, and the shared folders with it."""


class _OtherInstall(_Stays):
    """The state belongs to a checkout that may still be used; its path is the message."""


@dataclass(frozen=True)
class RuntimeRemoval:
    root: Path
    project_root: Path
    stores: tuple[Path, ...] = ()
    states: tuple[Path, ...] = ()
    shared: tuple[Path, ...] = ()
    keep: tuple[str, ...] = ()

    @property
    def remove(self) -> tuple[Path, ...]:
        return self.states + self.shared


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


def _recorded_entries(store: Path) -> set[str]:
    """Entry names PM recorded in the store's facts; they cover packages Hermes no longer ships."""
    try:
        packages = json.loads((store / "facts.json").read_text(encoding="utf-8-sig"))["packages"].values()
        rows = [row for fact in packages for row in (fact, *(fact.get("previous") or []))]
        return {row["entry"] for row in rows if isinstance(row.get("entry"), str)}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return set()


def _store_entries(store: Path) -> re.Pattern[str]:
    """Entry names as the packages themselves spell them, whatever the version."""
    names = {get_package(name).store_entry("@", target) for name in all_packages() for target in ALL_TARGETS}
    names |= {f"{name}-@-{target}" for name in RETIRED_DEFAULTS for target in ALL_TARGETS}
    spelled = [re.escape(name).replace("@", _VERSION) for name in sorted(names)]
    entry = "|".join([*spelled, *(re.escape(name) for name in sorted(_recorded_entries(store)))])
    return re.compile(rf"{_STORE_SCRATCH}|(\.previous-(stage-)?)?({entry})")


def _shared_folders(root: Path, stores: tuple[Path, ...]) -> Iterator[_Folder]:
    for store in stores:
        yield _Folder(store, _store_entries(store))
    yield _Folder(root / "cache" / "uv", _UV_CACHE)
    yield _Folder(root / "cache" / "pnpm", _PNPM_CACHE)
    yield _Folder(root / "cache" / "partials", _PARTIALS)
    yield _Folder(root / "installs" / "test-environments", _POOL)
    # ``ensure_environment`` builds under the active profile's home.
    for environments in (root / "environments", *sorted(root.glob("profiles/*/environments"))):
        if not environments.is_dir() or _behind_link(environments, root):
            continue
        for environment in sorted(environments.iterdir()):
            with contextlib.suppress(InstallError, OSError):
                if _selection(environment):
                    yield _Folder(environment, _SIDE_ENVIRONMENT)


def _judge(state: Path, root: Path, project_root: Path, *, checkout_removed: bool) -> None:
    """Return when *state* goes with *project_root*; raise :class:`_Stays` when it does not.

    Going with it: its own state, those of worktrees inside it, and those of checkouts provably
    deleted already. Every launch leaves a state folder, a Desktop bundle's too, so one that is not
    provably ours or dead counts as an install in use.
    """
    if _is_link(state) or any(_is_link(path) for pattern in _STATE_PATHS for path in state.glob(pattern)):
        raise _Stays("it is or holds a link")
    if state.name == install_key(project_root):
        return
    try:
        recorded = (state / "inputs" / ".project-root").read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeDecodeError):
        recorded = ""
    if not recorded:
        raise _Stays("it does not say which install it belongs to")
    checkout = Path(recorded)
    if install_key(checkout) != state.name:
        raise _Stays("its recorded install does not match its name")
    if checkout.is_relative_to(project_root) and not (checkout_removed and checkout.exists()):
        return
    if not _is_orphan(state, root, None):
        raise _OtherInstall(recorded)


def _states(root: Path, project_root: Path, *, checkout_removed: bool) -> tuple[list[Path], list[str], list[str]]:
    """The states that go, the installs that stay, and a note for each state that cannot be judged."""
    installs = root / "installs"
    going: list[Path] = []
    others: list[str] = []
    unclear: list[str] = []
    if link := _behind_link(installs, root):
        return [], [], [f"{installs}: {link} is a link"]
    for state in sorted(installs.iterdir()) if installs.is_dir() else ():
        if not _STATE.fullmatch(state.name):
            continue
        try:
            _judge(state, root, project_root, checkout_removed=checkout_removed)
            going.append(state)
        except _OtherInstall as exc:
            others.append(str(exc))
        except _Stays as exc:
            unclear.append(f"{state}: {exc}")
    return going, others, unclear


def _why_shared(others: list[str], unclear: list[str]) -> str:
    if others:
        more = f" and {len(others) - 1} more" if len(others) > 1 else ""
        return f"another Hermes install may use it: {others[0]}{more}"
    return "an install that could not be checked may use it" if unclear else ""


def _stores(root: Path, project_root: Path) -> tuple[tuple[Path, ...], str]:
    """The tool stores inside the data root, and a note when this checkout's own is elsewhere."""
    default, own = root / "tools", store_root(project_root)
    if own == default or own.is_relative_to(project_root) or not own.is_dir():
        return (default,), ""
    if own != root and own.is_relative_to(root):
        return (default, own), ""
    return (default,), f"{own}: this tool folder is outside {root}"


def plan_removal(project_root: Path, home: Path) -> RuntimeRemoval:
    """What uninstalling *project_root* takes from the data root of *home*. Changes nothing."""
    root = get_default_hermes_root(home=home).resolve()
    plan = RuntimeRemoval(root, Path(project_root).resolve())
    shared: list[Path] = []
    try:
        stores, outside = _stores(root, plan.project_root)
        states, others, unclear = _states(root, plan.project_root, checkout_removed=False)
        keep = [*unclear, *([outside] if outside else [])]
        for folder in _shared_folders(root, stores):
            if not folder.path.is_dir():
                continue
            if link := _behind_link(folder.path, root):
                keep.append(f"{folder.path}: {link} is a link")
            elif reason := _why_shared(others, unclear):
                keep.append(f"{folder.path}: {reason}")
            elif _is_link(folder.path / ".install.lock"):
                keep.append(f"{folder.path}: its lock file is a link")
            else:
                ours, rest = folder.entries()
                shared += [folder.path] if ours else []
                keep += [f"{entry}: not recognised as created by Hermes" for entry in rest]
    except (OSError, RuntimeError) as exc:
        return replace(plan, keep=(f"{root}: could not check downloaded tools ({exc})",))
    return replace(plan, stores=stores, states=tuple(states), shared=tuple(shared), keep=tuple(keep))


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


def _remove_state(state: Path, plan: RuntimeRemoval) -> str | None:
    """Remove one install state; the reason when files stay. Raises :class:`_Stays` if it is not free.

    Windows keeps files this process itself has open, its own lease for one. Those hold nobody up.
    """
    _judge(state, plan.root, plan.project_root, checkout_removed=True)
    if _in_use(state):
        raise _Stays("a running Hermes process still uses it")
    with _install_lock(state) as locked:
        if not locked:
            raise _Stays("another Hermes process is changing it")
        _judge(state, plan.root, plan.project_root, checkout_removed=True)
        if _in_use(state):  # a launch takes its lease under this lock
            raise _Stays("a running Hermes process still uses it")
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


def _remove_folder(folder: _Folder) -> list[str]:
    ours, _ = folder.entries()
    trees = [entry for entry in ours if entry.is_dir()]
    kept = [f"{entry}: {reason}" for entry in trees if (reason := _remove_entry(entry))]
    if not any(entry.exists() for entry in trees if not entry.name.startswith(".reclaim-")):
        # The records go only once nothing they describe is left. Listed again: reclaiming an
        # environment leaves a lease file. The store lock is still held; see ``_drop_store_lock``.
        records = [entry for entry in folder.entries()[0] if not entry.is_dir() and entry.name != ".install.lock"]
        kept += [f"{entry}: {reason}" for entry in records if (reason := _remove_entry(entry))]
    return kept


def _drop_store_lock(folder: _Folder) -> None:
    """Remove a cleared folder's lock file, then the folder if nothing is left in it.

    On POSIX this runs while the lock is held, so a waiter sees the file go and retries (``lock_path``).
    Windows cannot unlink an open file: there it runs after the release, and an install that already
    waits for the lock keeps it.
    """
    with contextlib.suppress(OSError):
        if all(entry.name == ".install.lock" or entry.name.startswith(".reclaim-") for entry in folder.entries()[0]):
            (folder.path / ".install.lock").unlink(missing_ok=True)
        folder.path.rmdir()


@contextlib.contextmanager
def _store_locks(stores: tuple[Path, ...]) -> Iterator[bool]:
    """Hold every store's install lock; False when another PM operation keeps one."""
    held: list[int] = []
    try:
        for store in stores:
            if not store.is_dir() or _is_link(store):  # a linked store is neither written to nor removed
                continue
            fd = None if _is_link(store / ".install.lock") else lock_path(
                store / ".install.lock", timeout=_STORE_LOCK_SECONDS)
            if fd is None:
                yield False
                return
            held.append(fd)
        yield True
    finally:
        for fd in held:
            os.close(fd)


def _remove_shared(plan: RuntimeRemoval, cleared: set[Path], held: bool) -> tuple[list[Path], list[str]]:
    """Remove the planned shared folders, judged again under the store locks: an install may have
    started since the plan was made."""
    folders = [folder for folder in _shared_folders(plan.root, plan.stores) if folder.path in plan.shared]
    removed: list[Path] = []
    kept: list[str] = []
    done: list[_Folder] = []
    with _store_locks(tuple(store for store in plan.stores if store in plan.shared)) as locked:
        going, others, unclear = _states(plan.root, plan.project_root, checkout_removed=True)
        kept += [note for note in unclear if note not in plan.keep]
        back = [state for state in going if state not in cleared or (state / "facts.json").exists()]
        reason = _why_shared(others, unclear)
        if not reason and (held or back or not locked):
            reason = "a running Hermes process may still use it"
        for folder in folders:
            if reason or _behind_link(folder.path, plan.root):
                kept.append(f"{folder.path}: {reason or 'it is behind a link now'}")
                continue
            stuck = _remove_folder(folder)
            kept += stuck
            removed += [] if stuck else [folder.path]
            done.append(folder)
            if os.name != "nt":
                _drop_store_lock(folder)
    if os.name == "nt":
        for folder in done:
            _drop_store_lock(folder)
    return removed, kept


def remove(plan: RuntimeRemoval) -> tuple[list[Path], list[str]]:
    """Carry out *plan*; returns what it emptied or removed and a note for everything that stays."""
    kept = list(plan.keep)
    removed: list[Path] = []
    cleared: set[Path] = set()
    held = False
    for state in plan.states:
        try:
            reason = _remove_state(state, plan) if state.exists() else None
        except _OtherInstall as exc:
            kept.append(f"{state}: its install is still there: {exc}")
            held = True
            continue
        except _Stays as exc:
            kept.append(f"{state}: {exc}")
            held = True
            continue
        cleared.add(state)
        if reason:
            kept.append(f"{state}: {reason}")
        else:
            removed.append(state)
    if plan.shared:
        gone, stays = _remove_shared(plan, cleared, held)
        removed += gone
        kept += [note for note in stays if note not in kept]
    for parent in ({plan.root / "installs"} if plan.states else set()) | {path.parent for path in plan.shared}:
        if parent.name in ("installs", "environments") and not _is_link(parent):
            with contextlib.suppress(OSError):
                parent.rmdir()
    return removed, kept
