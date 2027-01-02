"""Stdlib-only recovery and lifetime protection for dependency generations."""
from __future__ import annotations

import atexit
import base64
from collections.abc import Callable, Iterable
from contextlib import ExitStack, contextmanager, suppress
import errno
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import time
import uuid

from pm.environments import (
    INCOMPLETE_GENERATION_MARKER,
    dependency_home_root,
    install_state_dir,
    runtime_facts_path,
)
# Private aliases: this module calls them through its globals (tests patch ``_atomic_bytes``
# here) and updaters shipped before PM import them by these names mid-swap
# (tests/compat/old_updater_surface.json). New code imports the pm.filesystem names.
from pm.filesystem import (
    durable_write_bytes as _atomic_bytes,
    file_digest as _digest,
    lock_fd as _lock,
    lock_matches_path,
    long_root,
    moved_lock,
    read_bytes_or_none as _bytes,
)

LOG = logging.getLogger(__name__)

# How long a process that only needs to READ the install state waits for a writer. The holder can
# be another profile's backend rebuilding the whole dependency environment (measured: tens of
# seconds on a bundle, minutes when a sync falls back to an sdist build), and a backend that never
# binds its port is worse than one that binds against the previous generation. Losers skip — the
# same rule boot_bootstrap._RecordLock states for home maintenance.
INSTALL_LOCK_TIMEOUT_SECONDS = 10.0

# Generation directories this process holds a lease on, with how many leases each. A long-lived
# service reads it to learn whether it pins a generation the install has since replaced.
_HELD: dict[Path, int] = {}

# A lease file younger than this is never a prune candidate: its creator may still sit between
# ``O_CREAT|O_EXCL`` and ``flock`` (two syscalls; the window is microseconds, the margin generous).
@contextmanager
def runtime_lock(project: Path, *, timeout: float | None = INSTALL_LOCK_TIMEOUT_SECONDS):
    """Hold the per-install dependency lock; yields True when held, False when the wait expired.

    Callers decide what a lost race means: readers skip the work the lock guards and carry on
    (``activate_dependencies`` still selects and leases the committed generation, unless it is
    built for another Python), writers that cannot be skipped pass ``timeout=None`` — an install
    the user asked for is theirs to wait on.
    """
    old, new = install_lock_paths(install_state_dir(project))
    with moved_lock(old, new, timeout=timeout) as held:
        if not held:
            LOG.warning("dependency lock still held after %ss; continuing without it (%s)", timeout, new)
        yield held


def install_lock_paths(state: Path) -> tuple[Path, Path]:
    """The install lock where releases before ``locks/`` existed take it, and where it lives now."""
    return state / ".install.lock", state / "locks" / "install.lock"


def _recover_plugin_publication(project: Path, row: dict, journal: Path) -> None:
    from hermes_cli.fs_utils import rmtree_force

    target, backup, metadata = (Path(row[key]) for key in ("target", "backup", "metadata"))
    home = dependency_home_root().resolve()
    if (not target.resolve().is_relative_to(home) or target.parent.name != "plugins"
            or backup.parent != target.parent or not backup.name.startswith(".previous-")
            or metadata != target.parent / ".install-metadata.json"):
        raise ValueError("plugin publication paths escape their home")
    committed = row.get("committed") or _digest(runtime_facts_path(project)) != row["facts_before"]
    if committed:
        if backup.exists():
            rmtree_force(long_root(backup))
    else:
        old = base64.b64decode(row["metadata_before"], validate=True) if row["metadata_before"] is not None else None
        current = _bytes(metadata)
        new = base64.b64decode(row["metadata_after"], validate=True)
        if current not in (old, new):
            raise ValueError("plugin metadata changed after publication; preserve it for manual recovery")
        if backup.exists():
            if target.exists():
                rmtree_force(long_root(target))
            os.replace(backup, target)
        elif not row["target_existed"] and target.exists():
            rmtree_force(long_root(target))
        if current != old:
            if old is None:
                metadata.unlink(missing_ok=True)
            else:
                _atomic_bytes(metadata, old)
    journal.unlink()


@contextmanager
def config_write_locks(configs: Iterable[Path]):
    """Take the local config writers' locks under runtime_lock, without importing the application.

    Several profiles may share one file. Acquire each lock once, in the same order across installs.
    """
    from hermes_cli.auth_store_paths import open_lock_file, store_lock_path

    def identity(config: Path) -> tuple[Path, Path, Path]:
        entry = config.parent.resolve() / config.name
        # Publication replaces a config symlink. Hold both locks through rollback.
        current = store_lock_path(entry, append_suffix=True).resolve()
        replacement = entry.with_name(entry.name + ".lock").resolve()
        return entry, current, replacement

    expected = {config: identity(config) for config in configs}
    locks = {lock for _, current, replacement in expected.values() for lock in (current, replacement)}
    with ExitStack() as stack:
        held: dict[Path, int] = {}
        for path in sorted(locks):
            handle = stack.enter_context(open_lock_file(path, "a+"))
            if not _lock(handle.fileno(), wait=True, timeout=INSTALL_LOCK_TIMEOUT_SECONDS):
                raise TimeoutError(f"Timed out waiting for the config file lock ({path})")
            held[path] = handle.fileno()
        # A profile can redirect to another locked home, or a new directory can take
        # the same name while we wait for a later lock. Check the entire set here.
        if (any(identity(config) != original for config, original in expected.items())
                or any(not lock_matches_path(fd, path) for path, fd in held.items())):
            raise OSError("config lock path changed while waiting; retry")
        yield


def _rollback_configs(configs: list[tuple[Path, bytes | None, str | None]]) -> None:
    rollback = []
    for config, previous, after in configs:
        current = _digest(config)
        prior = hashlib.sha256(previous).hexdigest() if previous is not None else None
        if current not in (prior, after):
            raise ValueError("config changed after publication began; preserve it for manual recovery")
        if current != prior:
            rollback.append((config, previous, after))
    # Untouched (possibly read-only) homes need no lock file. Check every target again after waiting.
    with config_write_locks(config for config, _, _ in rollback):
        restore_configs_locked(rollback)


def restore_configs_locked(rollback: list[tuple[Path, bytes | None, str | None]]) -> None:
    """Undo only our own writes while still holding every affected config lock."""
    if any(_digest(config) != after for config, _, after in rollback):
        raise ValueError("config changed during rollback; preserve it for manual recovery")
    for config, previous, _ in rollback:
        if previous is None:
            config.unlink(missing_ok=True)
        else:
            _atomic_bytes(config, previous)


def _read_publication(journal: Path, *, required: bool) -> dict | None:
    try:
        data = _bytes(journal)
    except OSError as exc:
        raise RuntimeError(f"cannot recover dependency publication: {journal}: {exc}") from exc
    if data is None:
        if required:
            raise RuntimeError(f"cannot recover dependency publication: {journal}: publication journal is missing")
        return None
    try:
        row = json.loads(data)
    except (ValueError, TypeError, RecursionError) as exc:
        raise RuntimeError(f"cannot recover dependency publication: {journal}: {exc}") from exc
    if not isinstance(row, dict):
        raise RuntimeError(f"cannot recover dependency publication: {journal}: publication record must be a JSON object")
    return row


def _validate_publication_record(row: dict) -> None:
    if "facts_before" not in row:
        raise ValueError("publication record is missing facts_before")
    if "committed" in row and not isinstance(row["committed"], bool):
        raise ValueError("publication committed marker must be a boolean")

    if row.get("kind") == "plugin":
        target, backup, metadata = (Path(row[key]) for key in ("target", "backup", "metadata"))
        home = dependency_home_root().resolve()
        if (not target.resolve().is_relative_to(home) or target.parent.name != "plugins"
                or backup.parent != target.parent or not backup.name.startswith(".previous-")
                or metadata != target.parent / ".install-metadata.json"):
            raise ValueError("plugin publication paths escape their home")
        if not isinstance(row["target_existed"], bool):
            raise ValueError("plugin target_existed must be a boolean")
        if row["metadata_before"] is not None:
            base64.b64decode(row["metadata_before"], validate=True)
        base64.b64decode(row["metadata_after"], validate=True)
        return

    entries = row["configs"] if "configs" in row else [row]
    if not isinstance(entries, list) or not entries:
        raise ValueError("publication configs must be a non-empty list")
    home = dependency_home_root().resolve()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("publication entry must be an object")
        config = Path(entry["config"])
        if config.name != "config.yaml" or not config.resolve().is_relative_to(home):
            raise ValueError("config path is outside Hermes state")
        previous = entry["previous"]
        if previous is not None:
            base64.b64decode(previous, validate=True)
        if not isinstance(entry["config_after"], str):
            raise ValueError("publication entry is missing config_after")


def recover_publication_after_failure(project: Path, error: BaseException) -> None:
    """Keep the publication failure primary while surfacing any failed recovery."""
    try:
        recover_publication(project)
    except BaseException as recovery_error:
        error.add_note(f"publication recovery also failed: {recovery_error}")
        raise error from recovery_error


def recover_publication(project: Path) -> None:
    """Recover while holding runtime_lock, before activation or another write."""
    journal = install_state_dir(project) / "publication.json"
    row = _read_publication(journal, required=False)
    if row is None:
        return
    try:
        _validate_publication_record(row)
        if row.get("kind") == "plugin":
            _recover_plugin_publication(project, row, journal)
            return
        # One row may carry several configs (a plugin eviction edits every home that enables it).
        entries = row["configs"] if "configs" in row else [row]
        configs = []
        for entry in entries:
            config = Path(entry["config"])
            previous = base64.b64decode(entry["previous"], validate=True) if entry["previous"] is not None else None
            configs.append((config, previous, entry.get("config_after")))
        if not row.get("committed") and _digest(runtime_facts_path(project)) == row["facts_before"]:
            _rollback_configs(configs)
        journal.unlink()
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
        raise RuntimeError(f"cannot recover dependency publication: {journal}: {exc}") from exc


def finish_publication(project: Path) -> None:
    """Persist a commit even when code/config changed without a new generation."""
    journal = install_state_dir(project) / "publication.json"
    row = _read_publication(journal, required=True)
    if row is None:
        raise RuntimeError(f"cannot recover dependency publication: {journal}: publication journal is missing")
    try:
        _validate_publication_record(row)
    except (ValueError, KeyError, TypeError, OSError, RecursionError) as exc:
        raise RuntimeError(f"cannot recover dependency publication: {journal}: {exc}") from exc
    try:
        row["committed"] = True
        _atomic_bytes(journal, json.dumps(row).encode())
        recover_publication(project)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise RuntimeError(f"cannot recover dependency publication: {journal}: {exc}") from exc


def lease_generation(environment: Path) -> Callable[[], None]:
    """Hold a kernel lock until process exit; the returned callable releases it early.

    Call under ``runtime_lock`` at boot. Without the lock (``runtime_lock`` timed out) the
    caller must re-read the selection after leasing: an installer may have moved it in between,
    and an unselected, unleased generation is exactly what the collector removes.
    """
    return lease_directory(environment.parent)


def lease_dirs(generation: Path) -> list[Path]:
    """Where *generation*'s leases are taken now, then where releases before that took them.

    An install's generations lease from ``installs/<key>/leases/<kind>/<generation>``, outside the
    dependency tree, so that tree can be mounted read-only. Processes started on an earlier
    release still lease ``<generation>/.leases`` until they exit.
    """
    old = generation / ".leases"
    parent = generation.parent
    if parent.name == "environments":
        return [parent.parent / "leases" / "environments" / generation.name, old]
    if parent.name == "generations" and parent.parent.name == "pm-runtime":
        return [parent.parent.parent / "leases" / "pm-runtime" / generation.name, old]
    return [old]


def _make_lease_dirs(leases: Path) -> tuple[int, int] | None:
    """Return the install owner when root creates leases on another user's behalf."""
    if leases.name == ".leases" or getattr(os, "geteuid", lambda: 1)() != 0:
        leases.mkdir(parents=True, exist_ok=True)
        return None

    # A root docker exec may reach a generation before the gateway does. Walk
    # leases/<kind>/<generation> from the install, never chown through a link
    # or change the ownership of a directory provisioned by another user.
    state = leases.parents[2]
    with ExitStack() as stack:
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        # The install directory itself may be an operator's symlink (a bind-mounted
        # HERMES_HOME layout); only the entries below it are walked without links.
        parent = os.open(state, flags & ~os.O_NOFOLLOW)
        stack.callback(os.close, parent)
        owner = os.fstat(parent)
        if owner.st_uid == 0:
            leases.mkdir(parents=True, exist_ok=True)
            return None
        for name in leases.relative_to(state).parts:
            created = True
            try:
                os.mkdir(name, dir_fd=parent)
            except FileExistsError:
                created = False
            child = os.open(name, flags, dir_fd=parent)
            stack.callback(os.close, child)
            if created:
                try:
                    os.fchown(child, owner.st_uid, owner.st_gid)
                except OSError as exc:
                    # A container without CAP_CHOWN must not strand a root-only directory.
                    with suppress(OSError):
                        os.rmdir(name, dir_fd=parent)
                    exc.filename = str(leases)
                    raise
            elif os.fstat(child).st_uid == 0:
                # An earlier root run left this root-owned and the service user
                # locked out of the generation (#168959); hand it back.
                with suppress(OSError):
                    os.fchown(child, owner.st_uid, owner.st_gid)
            parent = child
        return owner.st_uid, owner.st_gid


def lease_directory(generation: Path) -> Callable[[], None]:
    """Pin a lease-managed generation directory for this process's lifetime."""
    if not (generation / ".lease-managed").is_file():
        return lambda: None  # Generations produced before leases stay conservatively retained.
    leases = lease_dirs(generation)[0]
    owner = _make_lease_dirs(leases)
    _prune_unlocked_leases(leases)
    while True:
        lease = leases / uuid.uuid4().hex
        fd = os.open(lease, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        try:
            _lock(fd, wait=True)
            if owner is not None:
                # The install owner must be able to probe a 0600 lease after a hard exit.
                try:
                    os.fchown(fd, *owner)
                except OSError as exc:
                    with suppress(OSError):
                        lease.unlink()
                    exc.filename = str(lease)
                    raise
        except BaseException:
            os.close(fd)
            raise
        # Create and flock are two syscalls; a peer's prune (pm workers and launch run outside
        # ``runtime_lock``) can lock-and-unlink the file in between, and we would then hold an
        # unlinked inode invisible to every collector. The pruner only unlinks while holding the
        # lock, so once we hold it the path is either still ours or already gone for good.
        if lease.exists():
            break
        os.close(fd)
    _HELD[generation] = _HELD.get(generation, 0) + 1

    def release() -> None:
        atexit.unregister(release)
        os.close(fd)
        if _HELD.get(generation, 0) > 1:
            _HELD[generation] -= 1
        else:
            _HELD.pop(generation, None)
        # Best effort: the collector ignores unlocked lease files, but one per
        # invocation would otherwise accumulate for the life of the generation.
        with suppress(OSError):
            lease.unlink()

    atexit.register(release)
    return release


def held_generations() -> list[Path]:
    """The lease-managed generation directories this process currently holds a lease on."""
    return list(_HELD)


def collect_generations(
    project: Path, *, min_age_seconds: float = 86400, leased_generations: list[Path] | None = None
) -> list[Path]:
    """Remove unselected lease-managed generations after their readers exit.

    Generations skipped because a live lease still pins them are appended to
    ``leased_generations`` when given, so a caller like ``pm gc`` can report them
    instead of printing a bare zero that reads as "nothing to reclaim".
    An interrupted build is eligible immediately once the install lock is free.

    A process whose launcher named its state folder collects nothing: no generation of the install is
    its to reclaim, and the journal the collector replays first would come from a folder the process
    itself can write (``pm.environments.named_install_state_dir``)."""
    from pm.environments import named_install_state_dir, selected_venv
    removed = []
    root = install_state_dir(project)
    if named_install_state_dir() is not None or not root.exists():
        return removed
    with runtime_lock(project) as held:
        if not held:
            return removed  # maintenance: another process owns the install, skip rather than queue
        recover_publication(project)
        selected = selected_venv(project).parent.resolve()
        generations = root / "environments"
        if not generations.is_dir():
            return removed
        for generation in generations.iterdir():
            if generation.is_symlink() or not generation.is_dir() or generation.resolve() == selected:
                continue
            marker = generation / ".lease-managed"
            if not marker.is_file():
                continue
            # A pin is reported whatever the age: right after a plugin install the superseded
            # generation is young, and that is exactly when "removed 0" needs explaining.
            if leases_held(generation):
                if leased_generations is not None:
                    leased_generations.append(generation)
            elif (generation / INCOMPLETE_GENERATION_MARKER).is_file():
                try:
                    _remove_interrupted_build(generation)
                except OSError as exc:
                    LOG.warning("interrupted dependency build kept for the next collection: %s", exc)
                    continue
                removed.append(generation)
            elif time.time() - marker.stat().st_mtime >= min_age_seconds:
                shutil.rmtree(long_root(generation))
                removed.append(generation)
        collect_lease_dirs(root / "leases" / "environments", generations)
    return removed


def _remove_interrupted_build(generation: Path) -> None:
    """Remove a build that never finished, its markers last.

    A build child can outlive its killed parent (uv, a build backend) and keep writing here after
    the install lock is gone. Removing its output first means a removal that fails part way, or
    finds output written meanwhile, keeps both markers, so the next collection retries instead of
    leaving an unmarked tree that no collection visits.
    """
    markers = (generation / INCOMPLETE_GENERATION_MARKER, generation / ".lease-managed")
    for entry in generation.iterdir():
        if entry in markers:
            continue
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(long_root(entry))
        else:
            entry.unlink()
    if any(entry not in markers for entry in generation.iterdir()):
        raise OSError(errno.ENOTEMPTY, "an interrupted build is still writing", str(generation))
    for marker in markers:
        marker.unlink()
    try:
        generation.rmdir()
    except OSError:
        for marker in markers:  # a write after the scan above: re-mark it so the next run retries
            marker.touch()
        raise


def leases_held(generation: Path) -> bool:
    """True while any process still holds a lease taken by ``lease_directory``."""
    return any([_prune_unlocked_leases(leases) for leases in lease_dirs(generation)])


def leased_by_others(generation: Path) -> bool:
    """``leases_held``, not counting the leases this process took itself."""
    if not leases_held(generation):
        return False
    live = sum(1 for leases in lease_dirs(generation) for _ in leases.glob("*"))
    return live > _HELD.get(generation, 0)


def collect_lease_dirs(leases: Path, generations: Path) -> None:
    """Remove the lease directories under *leases* whose generation is gone and nothing holds."""
    if not leases.is_dir():
        return
    for directory in leases.iterdir():
        if not (generations / directory.name).exists() and not _prune_unlocked_leases(directory):
            with suppress(OSError):
                directory.rmdir()  # a lease taken since the prune keeps it


def _open_lease_probe(lease: Path) -> int:
    """Let a Windows pruner unlink while still holding its exclusion lock.

    Creator handles deliberately keep their ordinary sharing: an open creator
    between O_EXCL and locking must still prevent a peer from deleting its lease.
    """
    if os.name != "nt":
        return os.open(lease, os.O_RDWR)

    import ctypes
    from ctypes import wintypes
    import msvcrt

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    # GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | WRITE | DELETE, OPEN_EXISTING.
    handle = kernel32.CreateFileW(str(lease), 0xC0000000, 0x7, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        # The CRT owns the handle after conversion; os.close releases it and its lock.
        return msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        kernel32.CloseHandle(handle)
        raise


def _prune_unlocked_leases(leases: Path) -> bool:
    """Remove abandoned lease files and report whether any live lock remains.

    Kernel locks disappear even when ``execv``, ``os._exit`` or a crash bypasses
    ``atexit``. Cleaning those unlocked files whenever a reader arrives bounds leaks in
    the selected generation too, which generation GC intentionally never visits.

    Fail closed: a lease this user cannot open or remove is held, never a boot failure.
    """
    held = False
    for lease in leases.glob("*"):
        try:
            fd = _open_lease_probe(lease)
        except FileNotFoundError:
            continue
        except OSError:
            held = True
            continue
        try:
            if not _lock(fd, wait=False):
                held = True
            else:
                try:
                    lease.unlink()
                except FileNotFoundError:
                    pass  # A peer already removed it.
                except OSError:
                    held = True
        finally:
            os.close(fd)
    return held
