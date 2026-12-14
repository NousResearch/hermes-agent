"""Per-skill mutation locks for ``skill_manage``.

Every mutation takes the profile's own per-skill lock, exactly as before. It also takes one lock for
the skill folder the write will change, kept in one directory every profile of this Hermes install
shares (``<hermes root>/skills/.locks/targets``) and named by a digest of the folder's real path. Every
profile whose write resolves to one folder therefore takes one common lock, whatever name it used,
whichever roots it configured, and whatever SKILL.md files sit above the folder (a skill nested in
another skill's folder, a folder becoming or ceasing to be a skill mid-batch); and no lock is ever
placed inside a skill's folder (the lock directory is the one main's target lock uses, so a process
still running main's code takes the same lock). Origin-owned state (``_skills_dir``, ``_find_skill``,
``_resolve_skill_dir``) is reached lazily via ``tools.skill_manager_tool`` so test patches keep
working."""

import errno
import hashlib
import os
import time
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Optional

import hermes_constants
from tools import skill_usage as su


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()


def _skill_lock_path(name: str) -> Path:
    """The profile's own per-skill lock file under ``<skills>/.locks/`` (same idiom as the usage
    ledger's ``.usage.json.lock``), never inside the skill dir so delete/recreate cannot unlink it
    under a waiting writer. Keyed by a digest of the basename so ``foo`` and ``category/foo`` share
    one lock and no name can hit a filesystem limit (callers validate the basename first)."""
    from tools import skill_manager_tool as _smt  # health: allow PLC0415 -- skill_manager_tool imports this module at load; same lazy reach as skill_manager_batch/guards
    return _smt._skills_dir() / ".locks" / f"{_digest(Path(name).name)}.lock"


def _folder_lock(target: Path) -> Path:
    """The lock of skill folder *target*: in the lock directory of this Hermes install (shared by
    all its profiles; main's ``.locks/targets``, which skill discovery ignores), named by a digest of
    the folder's real path, the same name main gives it. It
    depends on nothing but that path: not on the roots a profile lists, the name form used, or which
    folders above it hold a SKILL.md, so no write a batch makes can move it."""
    key = os.path.normcase(os.path.realpath(target))
    return hermes_constants.get_default_hermes_root() / "skills" / ".locks" / "targets" / f"{_digest(key)}.lock"


def _skill_target_lock_path(name: str) -> Optional[Path]:
    """Main's existing-skill lock; absent if the name doesn't resolve to a skill."""
    from tools import skill_manager_tool as _smt  # health: allow PLC0415 -- skill_manager_tool imports this module during registration
    found = _smt._find_skill(name)
    return _folder_lock(found["path"]) if found else None


def _lock_identity(path: Path) -> str:
    """One lock file can be reached by several spellings (a symlinked skills dir or Hermes root).
    ``skill_file_lock`` is re-entrant per path string, so taking one file twice under two spellings
    would deadlock this thread on itself; locks are therefore deduplicated and ordered by real path."""
    return os.path.realpath(path)


def _lock_order(path: Path) -> tuple[int, str]:
    """Where a lock sits in the one order every writer takes locks in, main's order: every profile's
    own (name) lock first, then every folder lock, each group by real path. A folder lock lives in
    ``.locks/targets/``; an own lock directly in a skills dir's ``.locks/``."""
    real = Path(_lock_identity(path))
    return (1 if real.parent.name == "targets" and real.parent.parent.name == ".locks" else 0, str(real))


def _skill_lock_plan(names, create_targets: Optional[dict] = None) -> list[tuple[Path, bool]]:
    """Lock each profile name and each existing or prospective folder, once per real lock path."""
    name_paths = {_skill_lock_path(name) for name in names}
    folder_paths = {path for name in names if (path := _skill_target_lock_path(name)) is not None}
    folder_paths.update(_folder_lock(target) for target in (create_targets or {}).values())
    paths: dict[str, tuple[Path, bool]] = {}
    for group, folder in ((sorted(name_paths), False), (sorted(folder_paths), True)):
        for path in group:
            paths.setdefault(_lock_identity(path), (path, folder))
    return sorted(paths.values(), key=lambda entry: _lock_order(entry[0]))


# Every process takes its locks in one order (:func:`_lock_order`), so a wait can only close a cycle when this thread
# already holds a lock that sorts AFTER the one it needs: a nested call, e.g. a lifecycle hook writing a
# skill from inside another skill's mutation, or an operation inside a batch whose name now resolves to
# a folder the batch did not lock. Such a lock is waited for this long, then the call is refused
# (a refusal result at skill_manage's entry) instead of deadlocking.
_OUT_OF_ORDER_WAIT = 10.0

# What a non-blocking lock attempt reports when ANOTHER holder has the lock: fcntl.flock gives
# EWOULDBLOCK/EAGAIN (EACCES on some systems); msvcrt.locking gives EACCES, or EDEADLOCK after its own
# retries. Anything else (ENOLCK, no locking support, an open that fails) means the lock is unusable
# here, not busy.
_CONTENTION = frozenset({errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES, errno.EDEADLK})


# How one acquisition ended. A VALUE, decided where the lock attempt's error code is read: never an
# exception type that later code (a stream's cleanup, a context manager's exit) could replace.
_ACQUIRED, _BUSY, _UNUSABLE = "acquired", "busy", "unusable"

_BUSY_MESSAGE = ("skill lock {} is busy; it is needed out of lock order (a write nested in another skill "
                 "write, or a batch operation on a folder the batch did not lock), so the write is refused "
                 "rather than risk a deadlock; retry it")


def _lock_attempt(su, fd: int) -> None:
    """One non-blocking attempt on the raw descriptor *fd*; raises the platform's OSError."""
    if su.fcntl:
        su.fcntl.flock(fd, su.fcntl.LOCK_EX | su.fcntl.LOCK_NB)
        return
    if os.fstat(fd).st_size == 0:  # msvcrt locks a byte, so give the file one. O_APPEND puts it at the
        os.write(fd, b" ")  # end (never truncating), and os.write is unbuffered: nothing is written later
    os.lseek(fd, 0, os.SEEK_SET)
    su.msvcrt.locking(fd, su.msvcrt.LK_NBLCK, 1)


def _release(su, held: set, lock_path: Path, fd: int) -> None:
    """Forget, unlock and close an acquired lock; errors are swallowed (nothing is buffered)."""
    held.discard(lock_path)
    with suppress(OSError):
        if su.fcntl:
            su.fcntl.flock(fd, su.fcntl.LOCK_UN)
        else:
            os.lseek(fd, 0, os.SEEK_SET)
            su.msvcrt.locking(fd, su.msvcrt.LK_UNLCK, 1)
    with suppress(OSError):
        os.close(fd)


def _acquire_skill_lock(su, lock_path: Path, timeout: Optional[float]):
    """``(outcome, fd, error)`` for the lock file *lock_path*, through a raw unbuffered descriptor (the
    same file and lock as ``skill_file_lock``, so the two exclude each other). Non-blocking attempts are
    decided by their OS error code: one in ``_CONTENTION`` means another holder has the lock, so it is
    retried, for *timeout* seconds (None: no limit), and still held after that is ``_BUSY``; any other
    OSError (from the attempt, the msvcrt initializing byte, mkdir or open) is ``_UNUSABLE`` with that
    error. ``_ACQUIRED`` returns the locked descriptor, for :func:`_release`. (Kept here because
    tools/skill_usage.py is already over the repo's file-size cap and may not grow.)"""
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o666)
    except OSError as exc:
        return _UNUSABLE, None, exc
    deadline = None if timeout is None else time.monotonic() + timeout
    outcome = None
    try:
        while outcome is None:
            try:
                _lock_attempt(su, fd)
                return _ACQUIRED, fd, None
            except OSError as exc:
                if exc.errno not in _CONTENTION:
                    outcome = (_UNUSABLE, None, exc)
                elif deadline is not None and time.monotonic() >= deadline:
                    outcome = (_BUSY, None, None)
                else:
                    time.sleep(0.05)
    except BaseException:
        with suppress(OSError):
            os.close(fd)
        raise
    with suppress(OSError):  # never locked: nothing to unlock, and closing cannot change the outcome
        os.close(fd)
    return outcome


def _enter_skill_locks(stack: ExitStack, names, create_targets: Optional[dict] = None) -> Optional[str]:
    """Take every lock of an atomic batch (or one mutation) into *stack*, in one stable order
    (:func:`_lock_order`), without reentering locks already held by the thread. A refusal is returned
    before any mutation; the caller's stack releases any locks already taken.
    """
    if su.fcntl is None and su.msvcrt is None:
        return "Cannot acquire required skill locks: file locking is unavailable on this platform."
    held = getattr(su._held_locks, "paths", None)
    if held is None:
        held = su._held_locks.paths = set()
    try:
        held_ids = {_lock_identity(p) for p in held}
        top = max((_lock_order(p) for p in held), default=(-1, ""))
        plan = _skill_lock_plan(list(names), create_targets)
    except (OSError, ValueError) as exc:
        return f"Cannot determine required skill locks: {exc}"
    for lock_path, folder_only in plan:
        if _lock_identity(lock_path) in held_ids:
            continue
        wait = _OUT_OF_ORDER_WAIT if _lock_order(lock_path) < top else None  # out of order: bounded
        if not folder_only and wait is None:
            try:
                stack.enter_context(su.skill_file_lock(lock_path))
            except OSError as exc:
                return f"Cannot acquire required skill lock {lock_path}: {exc}"
            continue
        outcome, fd, error = _acquire_skill_lock(su, lock_path, wait)
        if outcome == _BUSY:
            return _BUSY_MESSAGE.format(lock_path)
        if outcome == _UNUSABLE:
            return f"Cannot acquire required skill lock {lock_path}: {error}"
        held.add(lock_path)
        stack.callback(_release, su, held, lock_path, fd)
    return None


def _enter_single_skill_locks(stack: ExitStack, name: str, action: str, category: Optional[str]) -> Optional[str]:
    """Plan the exact folder for a create, without resolving a category the handler will reject."""
    from tools import skill_manager_tool as _smt  # health: allow PLC0415 -- skill_manager_tool imports this module during registration
    targets = None
    if action == "create" and not _smt._validate_category(category):
        targets = {name: _smt._resolve_skill_dir(name, category)}
    return _enter_skill_locks(stack, [name], targets)


def _unlocked_folder_refusal(name: str, directory: Path) -> Optional[str]:
    """Refuse to use a newly resolved folder that the mutation did not lock.

    A concurrent create can publish SKILL.md after this writer's lock planning. The name lock
    identifies tool mutations; direct action-helper callers without a mutation lock are unchanged.
    """
    held = getattr(su._held_locks, "paths", ())
    try:
        identities = {_lock_identity(path) for path in held}
        if _lock_identity(_skill_lock_path(name)) not in identities:
            return None
        if _lock_identity(_folder_lock(directory)) not in identities:
            return f"Skill '{name}' resolved to a folder without its required skill lock; retry the write."
    except (OSError, ValueError) as exc:
        return f"Cannot verify required skill lock for '{name}': {exc}"
    return None


def _skill_mutation_lock(name: str):
    """Exclusive locks held across one skill's whole read-modify-write; thread-reentrant."""
    return _skill_mutation_locks([name])


def _skill_mutation_locks(names) -> ExitStack:
    """Already-held locks for callers using an ExitStack instead of a tool result."""
    with ExitStack() as stack:
        if (refusal := _enter_skill_locks(stack, names)) is not None:
            raise OSError(refusal)
        return stack.pop_all()
