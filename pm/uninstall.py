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
import os
from pathlib import Path
import re
import shutil
import time
import uuid

from hermes_cli.runtime_state import leased_by_others
from pm.defaults import DECLINED_FILENAME, RETIRED_DEFAULTS
from pm.environments import dependency_home_root, install_key, store_root
from pm.extras import DECLINED_EXTRAS_FILENAME
from pm.filesystem import is_junction, lock_path, long_root, remove_tree
from pm.install_states import _install_lock, _is_orphan, _remove_contents, _unlink_locks
from pm.operations import _reclaim, _selection
from pm.package import InstallError, StatePackage
from pm.registry import all_packages, get_package
from pm.store import ALL_TARGETS

_STATE = re.compile(r"[0-9a-f]{16}")
_GENERATION = re.compile(r"gen-[0-9a-f]{32}")
_ASIDE = r"\.reclaim-[0-9a-f]{32}"
_POOL = re.compile(r"gen-[0-9a-f]{32}(\.lease|\.lock)?|\.trash-gen-[0-9a-f]{32}-[0-9a-f]{8}")
# What the user chose not to install. A reinstall at the same path reads it, so it is data.
_CHOICES = frozenset({DECLINED_FILENAME, DECLINED_EXTRAS_FILENAME})
_UNINSTALLED = ".uninstalled"  # holds the path of the checkout that was removed
_INSTALL_RECORDS = ("facts.json", "inputs/.project-root", "pm-runtime/selected.json")
_SIDE_ENVIRONMENT = re.compile(r"active\.json|\.install\.lock|" + _POOL.pattern)
_UV_CACHE = re.compile(
    r"(archive|binaries|builds|environments|flat-index|git|interpreter|python|sdists|simple|wheels)-v\d+"
    r"|CACHEDIR\.TAG|\.gitignore|\.lock|\.tmp[A-Za-z0-9]{6}|\.seeded|\.seeded-sdists"
    r"|\.seed-(marker-)?[a-z0-9_]{8}|\.seed-link-[0-9a-f]{32}|" + _ASIDE)
_PNPM_CACHE = re.compile(r"store|cache|state|" + _ASIDE)
_PARTIALS = re.compile(r"\.locks|[0-9a-f]{64}\.(part|ranges)|" + _ASIDE)
_VERSION = r"b?\d+(\.\d+)*(\+[0-9a-z]+)?"
# Packages PM no longer registers; an upgraded store may still hold them.
_RETIRED = (*RETIRED_DEFAULTS, "tirith")
_STORE_SCRATCH = (r"facts\.(json|corrupt)|\.install\.lock|\.publish-[a-z0-9_]{8}|fetch-[0-9a-f]{64}"
                  r"|\.staging-([a-z0-9_]{8}|git-bootstrap-\d+)|\.displaced-[0-9a-f]{32}|" + _ASIDE)
# What PM opens, prunes or unlinks inside an install state, shallowest first. rmtree never follows a link.
_STATE_PATHS = (
    "*", "inputs/.project-root", "locks/*", "leases/*", "leases/*/*", "leases/*/*/*",
    "environments/*", "environments/*/.leases", "environments/*/.leases/*", "pm-runtime/*",
    "pm-runtime/generations/*", "pm-runtime/generations/*/.leases", "pm-runtime/generations/*/.leases/*")
# Trees already renamed for removal; PM never takes them for a tool or an environment.
_SET_ASIDE = (".reclaim-", ".trash-")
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

    def link(self, root: Path) -> Path | None:
        """A link the folder is behind, or one in place of a lock, lease or selection PM would open."""
        if behind := _behind_link(self.path, root):
            return behind
        # The paths PM opens, not a scan for their names: a volume may ignore case.
        opened = [".install.lock", "active.json", *(f"{child.name}.lease" for child in sorted(self.path.iterdir())
                                                    if _GENERATION.fullmatch(child.name))]
        return next((self.path / name for name in opened
                     if self.owned.fullmatch(name) and _is_link(self.path / name)), None)


def _is_link(path: Path) -> bool:
    return path.is_symlink() or is_junction(path)


def _behind_link(path: Path, root: Path) -> Path | None:
    """The first link between *root* and *path*, itself included."""
    steps = [path, *path.parents]
    return next((step for step in reversed(steps[:steps.index(root)]) if _is_link(step)), None)


def _spelling(name: str, target: str) -> str:
    """A package's entry names as a pattern. Chromium's hold a bare revision, not its version."""
    spell = get_package(name).store_entry if name in all_packages() else f"{name}-{{}}-{{}}".format
    version = _VERSION if "+" in spell("0+1", target) else r"\d+"
    return re.escape(spell("@", target)).replace("@", version)


def _store_entries() -> re.Pattern[str]:
    names = [name for name in all_packages()
             if not isinstance(get_package(name), StatePackage) and not getattr(get_package(name), "pin_only", False)]
    entry = "|".join(sorted({_spelling(name, target) for name in (*names, *_RETIRED) for target in ALL_TARGETS})
                     + [r"chromium_headless_shell-\d+", r"agent-browser-\d+(\.\d+)*",
                        r"ffmpeg-\d+(\.\d+)*-(win32|linux)-(x64|arm64)"])
    return re.compile(rf"{_STORE_SCRATCH}|(\.previous-(stage-)?)?({entry})")


def _shared_folders(root: Path) -> Iterator[_Folder]:
    yield _Folder(root / "tools", _store_entries())
    yield _Folder(root / "cache" / "uv", _UV_CACHE)
    yield _Folder(root / "cache" / "pnpm", _PNPM_CACHE)
    yield _Folder(root / "cache" / "partials", _PARTIALS)
    yield _Folder(root / "installs" / "test-environments", _POOL)
    # ``ensure_environment`` builds under the active profile's home.
    for environments in (root / "environments", *sorted(root.glob("profiles/*/environments"))):
        if _behind_link(environments, root):
            yield _Folder(environments, _SIDE_ENVIRONMENT)  # reported, never opened
            continue
        for environment in sorted(environments.iterdir()) if environments.is_dir() else ():
            with contextlib.suppress(InstallError, OSError):
                if _is_link(environment) or _is_link(environment / "active.json") or _selection(environment):
                    yield _Folder(environment, _SIDE_ENVIRONMENT)


def _judge(state: Path, root: Path, project_root: Path, *, checkout_removed: bool) -> None:
    """Return when *state* goes with *project_root*; raise :class:`_Stays` when it does not.

    Going with it: its own state, those of worktrees inside it, and those of checkouts provably
    deleted already. Every launch leaves a state folder, a Desktop bundle's too, so one that is not
    provably ours or dead counts as an install in use.
    """
    if _holds_link(state):
        raise _Stays("it is or holds a link")
    own = state.name == install_key(project_root)
    try:
        recorded = (state / "inputs" / ".project-root").read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeDecodeError):
        recorded = ""
    if not recorded and not own:
        raise _Stays("it does not say which install it belongs to")
    checkout = Path(recorded) if recorded else project_root
    try:
        matches = install_key(checkout) == state.name
    except (OSError, RuntimeError, ValueError):  # a NUL byte or a link loop
        matches = False
    if not matches:
        raise _Stays("its recorded install does not match its name")
    if own:
        return
    if checkout.is_relative_to(project_root) and not (checkout_removed and checkout.exists()):
        return
    if not _is_orphan(state, root, None):
        raise _OtherInstall(recorded)


def _holds_link(state: Path) -> bool:
    return _is_link(state) or any(_is_link(path) for pattern in _STATE_PATHS for path in state.glob(pattern))


def _choices(state: Path) -> set[Path]:
    return {path for name in _CHOICES if not _is_link(path := state / name) and path.is_file()}


def _is_remainder(state: Path) -> bool:
    """Whether an uninstall left this state for the user's choices alone.

    An install at the same path brings the checkout back, and PM writes one of its records again.
    """
    if _holds_link(state):
        return False
    try:
        checkout = Path((state / _UNINSTALLED).read_text(encoding="utf-8"))
        return install_key(checkout) == state.name and not checkout.exists() and not any(
            (state / record).exists() for record in _INSTALL_RECORDS)
    except (OSError, RuntimeError, ValueError):
        return False


def _states(root: Path, project_root: Path, *, checkout_removed: bool) -> tuple[list[Path], list[str], list[str]]:
    """The states that go, the installs that stay, and a note for each state that cannot be judged."""
    installs = root / "installs"
    going: list[Path] = []
    others: list[str] = []
    unclear: list[str] = []
    if link := _behind_link(installs, root):
        return [], [], [f"{installs}: {link} is a link"]
    for state in sorted(installs.iterdir()) if installs.is_dir() else ():
        if not _STATE.fullmatch(state.name) or _is_remainder(state):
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


def plan_removal(project_root: Path) -> RuntimeRemoval:
    """What uninstalling *project_root* takes from the data root PM uses here. Changes nothing."""
    root = dependency_home_root().resolve()
    plan = RuntimeRemoval(root, Path(project_root).resolve())
    shared: list[Path] = []
    try:
        states, others, unclear = _states(root, plan.project_root, checkout_removed=False)
        own = root / "installs" / install_key(plan.project_root)
        keep = [*unclear, *(f"{path}: what you chose not to install"
                            for path in (sorted(_choices(own)) if own in states else ()))]
        store = store_root(plan.project_root)
        if store != root / "tools" and store.is_dir() and not store.is_relative_to(plan.project_root):
            keep.append(f"{store}: this tool folder is not the default one")
        for folder in _shared_folders(root):
            if not folder.path.is_dir():
                continue
            if reason := _why_shared(others, unclear):
                keep.append(f"{folder.path}: {reason}")
            elif link := folder.link(root):
                keep.append(f"{folder.path}: {link} is a link")
            else:
                ours, rest = folder.entries()
                shared += [folder.path] if ours else []
                keep += [f"{entry}: not recognised as created by Hermes" for entry in rest]
    except (OSError, RuntimeError) as exc:
        return replace(plan, keep=(f"{root}: could not check downloaded tools ({exc})",))
    return replace(plan, states=tuple(states), shared=tuple(shared), keep=tuple(keep))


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
        choices = _choices(state) if state.name == install_key(plan.project_root) else set()
        emptied = _remove_contents(state, frozenset(path.name for path in choices))
        if choices:
            (state / _UNINSTALLED).write_text(str(plan.project_root), encoding="utf-8")
        # With choices to keep, the record goes even when files stay: a later sweep of deleted
        # checkouts goes by it and would take the choices along.
        if emptied or choices:
            shutil.rmtree(long_root(state / "inputs"), ignore_errors=True)
        if os.name != "nt":
            _unlink_locks(state)
    if os.name == "nt":
        _unlink_locks(state)
    with contextlib.suppress(OSError):
        state.rmdir()
    left = [child for child in sorted(state.iterdir()) if child not in choices and child.name != _UNINSTALLED
            ] if state.exists() else []
    if not left:
        return None
    names = ", ".join(map(str, left)) if choices else "it"
    return f"a few files were still open; you can delete {names} once Hermes has exited"


def _remove_entry(entry: Path) -> str | None:
    """Remove one shared entry whole, or leave it whole; the reason when files stay.

    A tree is renamed first: half a tool under its own name could pass for an installed one.
    Windows allows that for a running program too, and PM clears ``.reclaim-*`` trees later.
    """
    try:
        if _GENERATION.fullmatch(entry.name):
            earlier = set(entry.parent.glob(f".trash-{entry.name}-*"))
            _reclaim(entry)  # leaves one a running process holds
            if entry.exists():
                return "a running process still uses it"
            left = next((path for path in entry.parent.glob(f".trash-{entry.name}-*") if path not in earlier), None)
            return f"still in use; you can delete {left} once Hermes has exited" if left else None
        if not entry.is_dir():
            entry.unlink(missing_ok=True)
            return None
        aside = entry if entry.name.startswith(_SET_ASIDE) else entry.with_name(f".reclaim-{uuid.uuid4().hex}")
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
    if not any(entry.exists() for entry in trees if not entry.name.startswith(_SET_ASIDE)):
        # The records go only once nothing they describe is left. The empty lock file stays: installers
        # wait on the file they opened (``Store.install_lock``), and a new one would let two run at once.
        # Listed again: reclaiming an environment leaves a lease file.
        records = [entry for entry in folder.entries()[0] if not entry.is_dir() and entry.name != ".install.lock"]
        kept += [f"{entry}: {reason}" for entry in records if (reason := _remove_entry(entry))]
    with contextlib.suppress(OSError):
        folder.path.rmdir()
    return kept


@contextlib.contextmanager
def _store_lock(store: Path) -> Iterator[bool]:
    """Hold the store's install lock; False when another PM operation keeps it."""
    lock = store / ".install.lock"
    fd = None if _is_link(store) or _is_link(lock) else lock_path(lock, timeout=_STORE_LOCK_SECONDS)
    try:
        yield fd is not None
    finally:
        if fd is not None:
            os.close(fd)


def _remove_shared(plan: RuntimeRemoval, cleared: set[Path], held: bool) -> tuple[list[Path], list[str]]:
    """Remove the planned shared folders, judged again under the store locks: an install may have
    started since the plan was made."""
    folders = [folder for folder in _shared_folders(plan.root) if folder.path in plan.shared]
    removed: list[Path] = []
    kept: list[str] = []
    store = plan.root / "tools"
    with _store_lock(store) if store in plan.shared else contextlib.nullcontext(True) as locked:
        going, others, unclear = _states(plan.root, plan.project_root, checkout_removed=True)
        kept += [note for note in unclear if note not in plan.keep]
        back = [state for state in going if state not in cleared or (state / "facts.json").exists()]
        reason = _why_shared(others, unclear)
        if not reason and (held or back or not locked):
            reason = "a running Hermes process may still use it"
        for folder in folders:
            if reason or folder.link(plan.root):
                kept.append(f"{folder.path}: {reason or 'it is or holds a link now'}")
                continue
            stuck = _remove_folder(folder)
            kept += stuck
            removed += [] if stuck else [folder.path]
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
