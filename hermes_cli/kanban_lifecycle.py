"""Per-slug lifecycle epochs: the fence between Kanban board owners and observers.

Hermes' board lifecycle operations (archive/delete, create/recreate, import,
backup restore) replace or remove a board's files. An observer that holds the
board open, such as the dashboard's ``view=signal`` socket, cannot always tell
from the path alone that the file it validated is gone: a recreated file can
reuse the inode number of a deleted one, and a restore pages new content into
the same inode. Each operation therefore publishes a new *epoch* for its slug,
as ``transition`` before touching any board file and as ``stable`` once done.
Observers remember the epoch they were admitted at and stop serving when it
changes.

The record lives at ``<kanban_home>/kanban/lifecycle/<slug>.json`` (lock:
``<slug>.lock``): outside ``boards/<slug>/``, which archive/delete move or
remove, and outside every database. Backups neither capture nor restore it.

* Readers (:func:`read_epoch`) never create or modify anything. A missing record
  is epoch ``0`` (no lifecycle operation of this Hermes ever ran for the slug);
  a record in ``transition``, unreadable or malformed raises
  :class:`LifecycleUnavailable` and must be served as unavailable, never as
  stable.
* Owners (:func:`owner_transition`) take a strict per-slug lock with a bounded
  wait and fail with :class:`LifecycleBusy` instead of proceeding unlocked;
  they publish only by staging file + ``os.replace`` (bounded retry for
  Windows sharing violations, no non-atomic fallback); and they leave
  ``transition`` in place when the mutation raises or the process dies, so the
  slug stays unavailable until the next owner operation on it recovers.

Writers that do not take part (an older Hermes during a mixed upgrade, external
scripts, anything renaming files outside Hermes) are outside this fence; the
observer's pathname identity check remains a best-effort detection for them.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Callable, Iterator, Optional

from agent.deadline import poll_until

_log = logging.getLogger(__name__)

_STABLE = "stable"
_TRANSITION = "transition"
_LOCK_TIMEOUT_SECONDS = 15.0
_LOCK_POLL_SECONDS = 0.05
_REPLACE_TIMEOUT_SECONDS = 2.0
_REPLACE_POLL_SECONDS = 0.05


class LifecycleError(OSError):
    """The lifecycle fence could not be read or advanced."""


class LifecycleUnavailable(LifecycleError):
    """The slug's lifecycle record is in transition, unreadable or malformed."""


class LifecycleBusy(LifecycleError):
    """Another owner held the slug's lifecycle lock past the deadline."""


def lifecycle_root() -> Path:
    """``<kanban_home>/kanban/lifecycle`` (shared by every profile, like the boards)."""
    return _kb.kanban_home() / "kanban" / "lifecycle"


def _canonical(slug: str) -> str:
    normed = _kb._normalize_board_slug(slug)
    if not normed or normed != slug:
        raise ValueError(f"board slug {slug!r} is not canonical")
    return normed


def _record_path(slug: str) -> Path:
    return lifecycle_root() / f"{_canonical(slug)}.json"


def _lock_path(slug: str) -> Path:
    return lifecycle_root() / f"{_canonical(slug)}.lock"


def _read_record(slug: str) -> Optional[tuple[int, str]]:
    """``(epoch, state)``, ``None`` when absent; unreadable/malformed raises."""
    path = _record_path(slug)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise LifecycleUnavailable(f"lifecycle record of board {slug!r} is unreadable") from exc
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise LifecycleUnavailable(f"lifecycle record of board {slug!r} is malformed") from exc
    epoch = data.get("epoch") if isinstance(data, dict) else None
    state = data.get("state") if isinstance(data, dict) else None
    if type(epoch) is not int or epoch < 1 or state not in (_STABLE, _TRANSITION):
        raise LifecycleUnavailable(f"lifecycle record of board {slug!r} is malformed")
    return epoch, state


def read_epoch(slug: str) -> int:
    """Current stable epoch of ``slug`` (``0`` when no operation ever ran).

    Read-only. Raises :class:`LifecycleUnavailable` while an owner operation is
    in progress or was interrupted, and when the record cannot be trusted.
    """
    record = _read_record(slug)
    if record is None:
        return 0
    epoch, state = record
    if state != _STABLE:
        raise LifecycleUnavailable(f"a lifecycle operation on board {slug!r} is in progress")
    return epoch


def _fsync_dir(path: Path) -> None:
    if os.name == "nt":  # directories cannot be opened for fsync on Windows
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(slug: str, epoch: int, state: str) -> None:
    """Atomically replace the record; raise :class:`LifecycleError` if that is impossible."""
    root = lifecycle_root()
    target = _record_path(slug)
    payload = json.dumps({"epoch": epoch, "state": state}, sort_keys=True).encode("utf-8")
    staging: Optional[str] = None
    try:
        fd, staged = tempfile.mkstemp(dir=str(root), prefix=f".{slug}.", suffix=".tmp")
        staging = staged
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())

        def _replace() -> bool:
            try:
                os.replace(staged, target)
            except PermissionError:
                # Windows: a reader holding the record open is a sharing violation;
                # retry within the deadline. Never fall back to a non-atomic copy.
                return False
            return True

        if not poll_until(_replace, _REPLACE_TIMEOUT_SECONDS, _REPLACE_POLL_SECONDS):
            raise PermissionError(f"could not replace {target} within {_REPLACE_TIMEOUT_SECONDS:.0f}s")
        staging = None
        _fsync_dir(root)
    except OSError as exc:
        raise LifecycleError(f"could not publish the lifecycle epoch of board {slug!r}: {exc}") from exc
    finally:
        if staging is not None:
            with contextlib.suppress(OSError):
                os.unlink(staging)


@contextlib.contextmanager
def _strict_lock(slug: str) -> Iterator[None]:
    """Exclusive per-slug owner lock (``flock`` / ``msvcrt``); never proceeds unlocked."""
    from hermes_cli.kanban_db_connect import _try_lock_nb, _unlock

    root = lifecycle_root()
    root.mkdir(parents=True, exist_ok=True)
    handle = _lock_path(slug).open("a+b")
    acquired = False
    try:
        def _try() -> bool:
            try:
                return _try_lock_nb(handle)
            except OSError:  # Windows reports a held range as an error
                return False

        acquired = bool(poll_until(_try, _LOCK_TIMEOUT_SECONDS, _LOCK_POLL_SECONDS))
        if not acquired:
            raise LifecycleBusy(
                f"another lifecycle operation holds board {slug!r} "
                f"(lock not acquired within {_LOCK_TIMEOUT_SECONDS:.0f}s)"
            )
        yield
    finally:
        try:
            if acquired:
                _unlock(handle)
        finally:
            handle.close()


@contextlib.contextmanager
def owner_transition(slug: str, *, needed: Optional[Callable[[], bool]] = None) -> Iterator[Optional[int]]:
    """Run one lifecycle mutation of ``slug`` behind the fence; yields the new epoch.

    Under the strict lock: publish ``(E+1, transition)``, run the body, publish
    ``(E+1, stable)``. If the body raises, or the process dies, the record stays
    in ``transition`` (observers answer "unavailable") until the next owner
    operation on the slug, which always advances past it.

    ``needed`` (evaluated under the lock) lets an idempotent operation skip the
    epoch when it will not replace the board; the body then runs under the lock
    with ``None`` yielded. A pending ``transition`` is recovered regardless.
    """
    normed = _canonical(slug)
    with _strict_lock(normed):
        try:
            record = _read_record(normed)
        except LifecycleUnavailable:
            # A record we cannot parse gives no epoch to continue from: pick one
            # no reader can have been admitted at, so it still only moves forward.
            _log.warning("kanban lifecycle record of board %r is corrupt; re-publishing it", normed)
            record = (time.time_ns(), _TRANSITION)
        pending = record is not None and record[1] != _STABLE
        if not pending and needed is not None and not needed():
            yield None
            return
        epoch = (record[0] if record else 0) + 1
        _publish(normed, epoch, _TRANSITION)
        yield epoch
        _publish(normed, epoch, _STABLE)


def slug_for_db_path(path: Path) -> Optional[str]:
    """Slug whose live board database is ``path`` (``None`` for any other file)."""
    try:
        resolved = Path(path).resolve()
        home = _kb.kanban_home().resolve()
    except OSError:
        return None
    if resolved == home / "kanban.db":
        return _kb.DEFAULT_BOARD
    if resolved.name != "kanban.db" or resolved.parent.parent != home / "kanban" / "boards":
        return None
    try:
        normed = _kb._normalize_board_slug(resolved.parent.name)
    except ValueError:
        return None
    return normed if normed == resolved.parent.name else None


@contextlib.contextmanager
def restore_fence(path: Path) -> Iterator[None]:
    """Advance the epoch of the board whose database ``path`` is around its restore."""
    slug = slug_for_db_path(path)
    if slug is None:
        yield
        return
    with owner_transition(slug):
        yield


# Late-bound origin namespace, like ``kanban_db_boards``: imported last so
# ``kanban_db`` can import this module without a cycle.
from hermes_cli import kanban_db as _kb
