"""Board metadata (``board.json``) and board lifecycle management for the Kanban DB:
read/write of per-board display metadata, board creation/discovery/archival, the
``board.json``-as-identity-marker rule, and the per-slug lifecycle epochs that
fence board owners from observers.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached
late-bound via ``_kb`` (import-cycle breaking) so monkeypatching
``kanban_db.<name>`` keeps working.

Lifecycle epochs
----------------
Board lifecycle operations (archive/delete, create/recreate, import, backup
restore) replace or remove a board's files. An observer that holds the board
open, such as the dashboard's ``view=signal`` socket, cannot always tell from
the path alone that the file it validated is gone: a recreated file can reuse
the inode number of a deleted one, and a restore pages new content into the
same inode. Each operation therefore publishes a new *epoch* for its slug, as
``transition`` before touching any board file and as ``stable`` once done.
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
* Every published epoch also gives the board database's event history a new
  generation before turning ``stable``: a restore rewinds the event ids, an
  import brings another history, a recreate starts over. A signal client that
  resumes with a cursor and generation from before the operation is therefore
  told to reset instead of skipping ids that now name different events.

Writers that do not take part (an older Hermes during a mixed upgrade, external
scripts, anything renaming files outside Hermes) are outside this fence; the
observer's pathname identity check remains a best-effort detection for them.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import tempfile
import time
from typing import Any, Callable, Iterator
from typing import Optional
from pathlib import Path

from agent.deadline import poll_until


def _dir_holds_board(d: Path) -> bool:
    # ``board.json`` is the identity marker: archive/hard-delete both leave the
    # directory without it, and a stale ``connect(board=slug)`` used to leave a
    # ``kanban.db``-only stub that resurfaced in the board list as an empty
    # active board (#43243). Discovery must therefore require the metadata
    # file; a DB-only directory is a stub to ignore, never a board.
    return (d / "board.json").exists()


def board_metadata_path(board: Optional[str] = None) -> Path:
    """``board.json`` path — display metadata only; the directory slug is the identity."""
    return _kb.board_dir(_kb._slug_or_default(board)) / "board.json"


def _default_board_display_name(slug: str) -> str:
    """``atm10-server`` -> ``Atm10 Server``."""
    return " ".join(part.capitalize() for part in slug.replace("_", "-").split("-") if part) or slug


def read_board_metadata(board: Optional[str] = None) -> dict:
    """``board.json`` merged over defaults, plus ``slug`` and ``db_path``. Never
    raises — a missing/malformed file yields the synthesized entry."""
    slug = _kb._slug_or_default(board)
    meta: dict[str, Any] = {
        "slug": slug,
        "name": _default_board_display_name(slug),
        "description": "",
        "icon": "",
        "color": "",
        "default_workdir": None,
        # Project scope: new tasks inherit it (deterministic worktree + branch).
        "project_id": None,
        "created_at": None,
        "archived": False,
    }
    try:
        p = board_metadata_path(slug)
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                # Never let the metadata file claim a different slug than
                # its directory — trust the filesystem.
                raw["slug"] = slug
                meta.update(raw)
    except (OSError, json.JSONDecodeError):
        pass
    meta["db_path"] = str(_kb.kanban_db_path(slug))
    return meta


def write_board_metadata(
    board: Optional[str], *, name: Optional[str] = None, description: Optional[str] = None,
    icon: Optional[str] = None, color: Optional[str] = None, archived: Optional[bool] = None,
    default_workdir: Optional[str] = None, project_id: Optional[str] = None,
) -> dict:
    """Create/update ``board.json``; unmentioned fields are preserved, ``created_at``
    set on first write. ``project_id``/``default_workdir``: ``None`` = unchanged,
    "" = clear (``project_id`` is not validated here)."""
    _kb._assert_not_delegated_child_mutation()
    slug = _kb._slug_or_default(board)
    meta = read_board_metadata(slug)
    # db_path is derived on every read; never persist it into board.json.
    meta.pop("db_path", None)
    if name is not None:
        meta["name"] = str(name).strip() or _default_board_display_name(slug)
    for key, value in (("description", description), ("icon", icon), ("color", color)):
        if value is not None:
            meta[key] = str(value)
    if archived is not None:
        meta["archived"] = bool(archived)
    for key, value in (("default_workdir", default_workdir), ("project_id", project_id)):
        if value is not None:
            meta[key] = str(value) if value else None
    if not meta.get("created_at"):
        meta["created_at"] = int(time.time())
    path = board_metadata_path(slug)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    meta["db_path"] = str(_kb.kanban_db_path(slug))
    return meta


def create_board(
    slug: str, *, name: Optional[str] = None, description: Optional[str] = None,
    icon: Optional[str] = None, color: Optional[str] = None, default_workdir: Optional[str] = None,
    project_id: Optional[str] = None,
) -> dict:
    """Create board dir + DB + metadata (``mkdir -p`` semantics: existing board returns its metadata)."""
    normed = _kb._require_slug(slug)

    def _new_incarnation() -> bool:
        # Re-creating a live board only refreshes metadata; anything else
        # (new slug, archived tombstone, missing DB) is a new incarnation.
        return not (_kb.board_exists(normed) and not read_board_metadata(normed).get("archived")
                    and _kb.kanban_db_path(normed).is_file())

    with owner_transition(normed, needed=_new_incarnation):
        # Explicit creation clears any archived tombstone at this slug (left by
        # remove_board(archive=True)) — otherwise _kb.init_db() below would rightly
        # refuse to recreate the archived board's DB (#43243).
        meta = write_board_metadata(
            normed, name=name, description=description, icon=icon, color=color,
            default_workdir=default_workdir, project_id=project_id, archived=False,
        )
        # Touch the DB so list_boards() sees it immediately.
        _kb.init_db(board=normed)
    return meta


def list_boards(*, include_archived: bool = True) -> list[dict]:
    """Metadata for every board: ``default`` first (always present), then
    ``boards/<slug>/`` dirs holding a ``kanban.db`` or ``board.json``, sorted."""
    entries = [read_board_metadata(_kb.DEFAULT_BOARD)]
    seen = {_kb.DEFAULT_BOARD}
    root = _kb.boards_root()
    if root.is_dir():
        for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
            if not child.is_dir():
                continue
            try:
                normed = _kb._normalize_board_slug(child.name)  # skip junk dirs, don't raise
            except ValueError:
                continue
            if not normed or normed in seen or not _dir_holds_board(child):
                continue
            meta = read_board_metadata(normed)
            if meta.get("archived") and not include_archived:
                continue
            entries.append(meta)
            seen.add(normed)
    return entries


def remove_board(slug: str, *, archive: bool = True) -> dict:
    """Archive (to ``boards/_archived/<slug>-<ts>/``) or delete a board;
    ``default`` cannot be removed. Returns ``{"slug", "action", "new_path"}``."""
    _kb._assert_not_delegated_child_mutation()
    normed = _kb._require_slug(slug)
    if normed == _kb.DEFAULT_BOARD:
        raise ValueError("the 'default' board cannot be removed")
    d = _kb.board_dir(normed)
    if not d.exists():
        raise ValueError(f"board {normed!r} does not exist")

    # If the user removed the currently-active board, revert to default.
    if _kb.get_current_board() == normed:
        _kb.clear_current_board()

    # A concurrent connect() after the rename recreates an empty DB file; drop
    # the init cache first so the schema pass re-runs on it.
    _kb._INITIALIZED_PATHS.discard(str((d / "kanban.db").resolve()))

    # The new lifecycle epoch is published before the board's files move, so
    # an observer admitted on this incarnation stops even if the path returns.
    with owner_transition(normed, needed=d.exists) as epoch:
        if not d.exists():
            if epoch is None:  # a concurrent owner removed it first; nothing published
                raise ValueError(f"board {normed!r} does not exist")
            # Recovering an interrupted removal whose files are already gone.
            return {"slug": normed, "action": "archived" if archive else "deleted", "new_path": ""}
        if archive:
            return _archive_board_dir(normed, d)
        import shutil
        shutil.rmtree(d)
    return {"slug": normed, "action": "deleted", "new_path": ""}


def _archive_board_dir(normed: str, d: Path) -> dict:
    """Move ``d`` under ``boards/_archived/`` and leave the archived tombstone."""
    # Capture display metadata before the move so the tombstone below keeps
    # the user's board name instead of falling back to a title-cased slug.
    prior_meta = read_board_metadata(normed)
    archive_root = _kb.boards_root() / "_archived"
    archive_root.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    target = archive_root / f"{normed}-{ts}"
    suffix = 1
    while target.exists():  # rapid double-archive
        target = archive_root / f"{normed}-{ts}-{suffix}"
        suffix += 1
    d.rename(target)
    # Leave an ``archived`` tombstone at the original slug. Stale dashboard
    # tabs / gateway pollers can keep calling connect(board=slug) after the
    # archive; without a marker the resurrect-guard cannot tell an archived
    # slug from a brand-new one and an empty board would reappear (#43243).
    write_board_metadata(
        normed,
        name=prior_meta.get("name"),
        description=prior_meta.get("description"),
        icon=prior_meta.get("icon"),
        color=prior_meta.get("color"),
        default_workdir=prior_meta.get("default_workdir"),
        project_id=prior_meta.get("project_id"),
        archived=True,
    )
    return {"slug": normed, "action": "archived", "new_path": str(target)}



# --- Lifecycle epochs (see module docstring) ---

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
    root = lifecycle_root()
    root.mkdir(parents=True, exist_ok=True)
    handle = _lock_path(slug).open("a+b")
    acquired = False
    try:
        def _try() -> bool:
            try:
                return _kbc._try_lock_nb(handle)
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
                _kbc._unlock(handle)
        finally:
            handle.close()


@contextlib.contextmanager
def owner_transition(slug: str, *, needed: Optional[Callable[[], bool]] = None) -> Iterator[Optional[int]]:
    """Run one lifecycle mutation of ``slug`` behind the fence; yields the new epoch.

    Under the strict lock: publish ``(E+1, transition)``, run the body, rotate
    the board's event generation, publish ``(E+1, stable)``. If the body or the
    rotation raises, or the process dies, the record stays in ``transition``
    (observers answer "unavailable") until the next owner operation on the
    slug, which always advances past it and rotates the generation itself.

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
            _kb._log.warning("kanban lifecycle record of board %r is corrupt; re-publishing it", normed)
            record = (time.time_ns(), _TRANSITION)
        pending = record is not None and record[1] != _STABLE
        if not pending and needed is not None and not needed():
            yield None
            return
        epoch = (record[0] if record else 0) + 1
        _publish(normed, epoch, _TRANSITION)
        yield epoch
        _rotate_event_history(normed)
        _publish(normed, epoch, _STABLE)


def _rotate_event_history(slug: str) -> None:
    """New event-history generation for the slug's live board database, if any.

    Runs while the record still says ``transition``, so no observer is served
    between the board's change and its new history identity.
    """
    home = _kb.kanban_home()
    path = home / "kanban.db" if slug == _kb.DEFAULT_BOARD else home / "kanban" / "boards" / slug / "kanban.db"
    if not path.is_file():
        return
    try:
        with _kbc.connect_closing(db_path=path) as conn, _kbc.write_txn(conn):
            _kb._rotate_event_generation(conn)
    except (sqlite3.Error, _kbc.KanbanDbCorruptError) as exc:
        # Restore callers report per-file OSErrors; the slug stays in transition.
        raise LifecycleError(f"could not rotate the event generation of board {slug!r}: {exc}") from exc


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
    """Advance the epoch of the board whose database ``path`` is around its restore.

    The restored bytes carry the backup's event generation and id sequence;
    :func:`owner_transition` rotates the generation before the epoch is stable.
    """
    slug = slug_for_db_path(path)
    if slug is None:
        yield
        return
    with owner_transition(slug):
        yield


# Late-bound origin namespaces (see module docstring); imported LAST so this
# module is fully populated before ``kanban_db`` (and, through it,
# ``kanban_db_connect``) imports from it, whichever of them is imported first.
from hermes_cli import kanban_db as _kb
from hermes_cli import kanban_db_connect as _kbc
