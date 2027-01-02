"""SQLite-safe restore and archive-member publish plumbing for backups.

Owns the restore side of ``hermes_cli.backup``: the page-copy SQLite restore
(``_safe_restore_db`` plus the foreign-holder scan) and the zip-member publish
helpers used by ``hermes import`` and ``/backup snapshot restore``.  Backup
*creation* (``run_backup``, full-zip writing) stays in ``hermes_cli.backup``,
which composes these helpers.
"""

import json
import logging
import os
import re
import shlex
import shutil
import sqlite3
import sys
import tempfile
import zipfile
from collections.abc import Iterable, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

# Stale-module bridge: this module binds ``utils.mkstemp_beside`` at import time, so a fresh
# import in a post-pull updater process (pre-handoff purge keeps root modules cached) dies
# unless the stale ``utils`` is dropped first. See hermes_cli.stale_modules.
from hermes_cli.stale_modules import drop_stale_root_modules

drop_stale_root_modules()

from agent.redact_approval_display import sanitize_command_for_display
from hermes_cli.archive_safe import archive_parts_or_empty, normalize_archive_parts
from hermes_cli.backup_members import restored_file_mode, sandbox_location
from hermes_cli.home_data_layout import external_lands_on_proxy_token
from hermes_cli.import_record import protected_destination
from hermes_constants import (
    _PROFILE_IDENTITY_MARKERS, get_default_hermes_root, get_hermes_home, profile_layout_name, profile_name_for_home,
)
from persistence.core.admin import AdminUnsupported
from persistence_assembly import open_store_admin
from sqlite_support import read_only_db_uri
from hermes_cli.config_backend import drop_other_access, nixos_manages_config_mode
from utils import (
    atomic_replace, mkstemp_beside, preserve_file_mode, preserve_file_owner, restore_file_mode,
    restore_file_owner,
)

logger = logging.getLogger(__name__)

# The database files the storage backend owns, by the names they keep in backups and snapshots: each profile's
# state.db and the root shared-state.db. Their copies, checks and restores go through the store admin.
_STORE_FILE_NAMES = frozenset({"state.db", "shared-state.db"})

# Under a home's ``cache/``: the full tool outputs its state.db points at by path.
SAVED_TOOL_RESULTS = frozenset({"spillover", "pruned"})

# The memory store's lock files are never archived or restored: a new file in place of the one a running save
# holds would let that save write over the restored memory.
MEMORY_LOCK_NAMES = frozenset({"MEMORY.md.lock", "USER.md.lock"})


def _is_store_file(path: Path) -> bool:
    """Whether *path* names a file the storage backend owns, as given or once resolved."""
    return path.name in _STORE_FILE_NAMES or path.resolve().name in _STORE_FILE_NAMES


def _foreign_db_holder_pids(db_path: Path) -> Optional[list[int]]:
    """PIDs of OTHER processes holding *db_path* or its WAL/SHM open.

    Linux-only ``/proc/<pid>/fd`` scan (no psutil dependency), preserving the
    kernel's ``(deleted)`` suffix so an already-unlinked sidecar generation —
    the #90950 split-brain fingerprint — still counts as held. Returns
    ``None`` when the scan is unavailable (non-Linux, or /proc unreadable);
    callers must treat ``None`` as "unknown", not as "no holders".
    """
    if not sys.platform.startswith("linux"):
        return None

    def _canonical(path: str) -> str:
        return os.path.normcase(
            os.path.abspath(path.removesuffix(" (deleted)"))
        )

    canonical_db = _canonical(os.fspath(db_path))
    watched = {canonical_db, canonical_db + "-wal", canonical_db + "-shm"}
    pids: list[int] = []
    try:
        own_pid = os.getpid()
        for pid_str in os.listdir("/proc"):
            if not pid_str.isdigit():
                continue
            pid = int(pid_str)
            if pid == own_pid:
                continue
            fd_dir = f"/proc/{pid}/fd"
            try:
                fds = os.listdir(fd_dir)
            except OSError:
                continue
            for fd in fds:
                try:
                    target = os.readlink(f"{fd_dir}/{fd}")
                except OSError:
                    continue
                if _canonical(target) in watched:
                    pids.append(pid)
                    break
    except OSError:
        return None
    return pids


def _auth_restore_target(dst: Path) -> Optional[Path]:
    """Writable auth-store path whose lock and publish name the same underlying file.

    A file symlink is resolved so refresh writers and restore take the same auth.lock. A hard-linked
    auth.json cannot be atomically replaced without splitting a deliberately shared store into two
    inodes, so that topology fails closed instead of silently breaking credential sharing.
    """
    try:
        if dst.exists():
            links = dst.stat().st_nlink
            if links > 1:
                logger.error(
                    "Refusing auth.json restore to %s: it has %d hard links; atomic replacement "
                    "would split a shared auth store",
                    dst,
                    links,
                )
                return None
        return dst.resolve(strict=False) if dst.is_symlink() else dst
    except (OSError, RuntimeError) as exc:
        logger.error("Refusing auth.json restore to %s: cannot resolve store identity: %s", dst, exc)
        return None


def _restore_auth_json(src: Path, dst: Path) -> bool:
    """Restore auth.json without rolling back a live single-use OAuth generation.

    The live read and final write share the canonical auth-store lock, so a concurrent refresh
    cannot land between preservation and publish.
    """
    try:
        snapshot_store = json.loads(src.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, UnicodeError) as exc:
        logger.error("Refusing auth.json restore from %s: %s", src, exc)
        return False
    if not isinstance(snapshot_store, dict):
        logger.error("Refusing auth.json restore from %s: top level is not an object", src)
        return False
    if not (
        isinstance(snapshot_store.get("providers"), dict)
        or isinstance(snapshot_store.get("credential_pool"), dict)
        or isinstance(snapshot_store.get("systems"), dict)
    ):
        logger.error("Refusing auth.json restore from %s: unrecognized auth-store shape", src)
        return False
    # Legacy "systems" stores are still valid snapshot input. Mirror auth._load_auth_store's
    # migration without asking that loader to create a .corrupt sidecar inside the snapshot.
    if (
        not isinstance(snapshot_store.get("providers"), dict)
        and not isinstance(snapshot_store.get("credential_pool"), dict)
        and isinstance(snapshot_store.get("systems"), dict)
    ):
        systems = snapshot_store["systems"]
        providers = {"nous": systems["nous_portal"]} if "nous_portal" in systems else {}
        # Match auth._load_auth_store's migration shape exactly: the legacy
        # "systems" container itself is obsolete and must not be written back.
        snapshot_store = {
            "providers": providers,
            "active_provider": "nous" if providers else None,
        }

    try:
        from hermes_cli.auth import _auth_store_lock, _load_auth_store, _save_auth_store
        from hermes_cli.auth_oauth_grants import (
            merge_snapshot_auth_preserving_live_single_use_grants,
        )

        target = _auth_restore_target(dst)
        if target is None:
            return False
        with _auth_store_lock(target_path=target):
            live_store = _load_auth_store(target)
            restored = merge_snapshot_auth_preserving_live_single_use_grants(
                snapshot_store, live_store
            )
            _save_auth_store(restored, target_path=target)
        return True
    except Exception as exc:
        logger.error("Failed to restore %s safely: %s", dst, exc)
        return False


_before_store_publish: ContextVar[Optional[Callable[[], None]]] = ContextVar("before_store_publish", default=None)


@contextmanager
def before_store_publish(fn: Callable[[], None]):
    """Run *fn* inside every store-file restore in this block, right before the file first
    changes and while no other connection can commit to it (``BackupAdmin.restore_from``)."""
    token = _before_store_publish.set(fn)
    try:
        yield
    finally:
        _before_store_publish.reset(token)


def _safe_restore_db(src: Path, dst: Path) -> bool:
    """Restore only while holding the destination authority's maintenance reservation.

    Returns ``False``, without touching *dst*, when *src* fails the SQLite
    integrity check, when the runtime owns the profile, or when a canonical
    ``state.db`` epoch floor cannot be proven. A store file is restored by its
    store admin, which carries the runtime-epoch floor and the ``before_store_publish`` hook.
    """
    if _is_store_file(dst):
        admin = open_store_admin(dst, read_only=False)
        return not isinstance(admin, AdminUnsupported) and admin.restore_from(
            src, before_publish=_before_store_publish.get())
    from gateway.runtime_ownership import OwnershipConflict, exclusive_maintenance
    from hermes_cli.backup import verify_sqlite_integrity

    # backup() copies pages without validating their contents; its fallback
    # copies bytes even when SQLite rejected the source. Neither may touch the
    # destination until the snapshot passes the existing bounded integrity policy.
    source_check = verify_sqlite_integrity(src)
    if not source_check["valid"]:
        logger.error("Refusing SQLite restore from %s: %s", src, source_check["message"])
        return False
    try:
        with exclusive_maintenance([dst.absolute().parent, dst.resolve().parent]):
            return _restore_db_pages(src, dst)
    except (OwnershipConflict, OSError, sqlite3.Error) as exc:
        logger.error("%s", exc)
        return False


def _restore_destination_epoch(dst: Path) -> int:
    """The runtime epoch a restore over the store file *dst* keeps, read by its store admin: 0 for a missing file or
    epoch row; ``OSError`` pointing at transcript salvage when it cannot be read."""
    admin = open_store_admin(dst)
    if isinstance(admin, AdminUnsupported):
        raise OSError(f"{admin.capability} is unsupported by the {admin.backend_kind} storage backend; "
                      f"refusing in-place restore of {dst}")
    return admin.restore_epoch_floor()


def _restore_db_pages(src: Path, dst: Path) -> bool:
    """Restore a SQLite database from snapshot *src* into live *dst*.

    Uses SQLite's backup() API to write snapshot pages into the live
    database file, preserving the file's inode and WAL state so that
    any other process still holding the DB open (gateway, dashboard,
    another CLI session) sees the restored data on the next read —
    instead of continuing to serve stale cached pages from a replaced
    inode.

    The old approach was ``unlink() + move()``, which replaced the file
    under any live connection.  SQLite connections cache pages in
    per-connection page caches keyed by inode; after an unlink+move the
    old inode still existed (the live connection held a reference), so
    that connection continued serving the pre-restore data while new
    connections saw the restored snapshot — a partial/inconsistent
    state (issue #65942).

    By writing pages through the backup API the file inode is preserved,
    the WAL journal is updated correctly, and all connections (old and
    new) converge on the restored data.

    Falls back to the unlink+move approach on failure ONLY when no other
    process or in-process connection holds the file: replacing the inode
    under a live holder is the #90950 split-brain, so that branch fails
    closed (returns ``False``) and the caller reports the file as skipped.
    Callers go through ``_safe_restore_db``, which validates *src* and holds
    the maintenance reservation around this publication.
    """
    from hermes_cli.sqlite_safe_read import connect_tracked

    dst_conn: Optional[sqlite3.Connection] = None
    widest_mode = 0o700  # of the restored file: a new one is owner-only, an existing one keeps its group bits
    try:
        if dst.exists():
            widest_mode = dst.stat().st_mode & 0o770
        else:
            # SQLite would create it with the umask's mode, and an interrupted restore would leave it that way.
            # The resolved path: O_EXCL refuses a link, and SQLite creates the file a dangling link names.
            os.close(os.open(os.path.realpath(dst), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        dst_conn = connect_tracked(str(dst), tracking_path=dst)
        try:
            # Force a WAL checkpoint so the backup starts from a clean
            # state rather than writing on top of a deep WAL.
            dst_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error as exc:
            # Optional: backup() still publishes over a deep WAL, just less tidily.
            logger.debug("Pre-restore WAL checkpoint of %s skipped: %s", dst, exc)
        src_conn = sqlite3.connect(read_only_db_uri(src), uri=True)  # health: allow HX015 -- the backup being restored, not a live store
        try:
            src_conn.backup(dst_conn)
        finally:
            src_conn.close()
        dst_conn.close()
        # Restore original file permissions from the snapshot, never wider than the live file's: snapshots
        # written by older releases are 0644 and would open up a live 0600 database.
        try:
            mode = src.stat().st_mode & widest_mode
            dst.chmod(mode)
        except OSError as exc:
            # The data is restored; only the snapshot's file mode could not be carried over.
            logger.warning("Restored %s but could not apply the snapshot's file mode: %s", dst, exc)
        return True
    except (sqlite3.Error, OSError, ValueError) as exc:  # ValueError: an unrepresentable path
        logger.warning("SQLite safe restore failed for %s -> %s: %s", src, dst, exc)
        # Release our own handle on *dst* before the fallback: on Windows an
        # open connection blocks unlink() with WinError 32, which would make
        # the fallback below dead code exactly when it is needed.
        if dst_conn is not None:
            try:
                dst_conn.close()
            except sqlite3.Error as close_exc:
                logger.debug("Closing %s before the fallback restore failed: %s", dst, close_exc)
        # Fallback: unlink+move (the old approach).  This still works for
        # the common case where no other process holds the DB open.
        from hermes_cli.sqlite_safe_read import (
            LiveConnectionError,
            offline_file_access,
        )

        try:
            # The store admin's scan covers Linux, macOS and Windows and reports
            # a scan it could not finish as a (-1, reason) holder. A backend
            # with no admin cannot scan at all, which is unknown, not clear.
            admin = open_store_admin(dst)
            holders = (
                [(-1, f"{admin.capability} is unsupported by the {admin.backend_kind} storage backend")]
                if isinstance(admin, AdminUnsupported)
                else admin.foreign_holders()
            )
            if holders:
                # Replacing the inode under a live holder is the #90950
                # corruption class: the holder keeps writing through a
                # deleted-inode fd (split brain), and removing its sidecars
                # detaches the WAL index it is checkpointing through. The
                # backup-API path above is the live-safe route; if it failed,
                # fail closed rather than corrupt.
                logger.error(
                    "Refusing unlink+move restore of %s: other processes hold "
                    "the database or its WAL open, or the holder scan could not "
                    "rule them out (%s). Stop them and retry.",
                    dst, holders,
                )
                return False
            # The foreign-pid scan above deliberately excludes THIS process,
            # but an in-process SessionDB (the agent's own handle during
            # /backup snapshot restore, a second SessionDB instance, a read pool)
            # is exactly as much of a live holder: unlinking the DB and its
            # sidecars under it leaves this process on deleted-inode fds —
            # the same #90950 split brain, produced first-party (proven live
            # on main: `/proc/self/fd` shows `state.db-wal (deleted)` right
            # after this fallback ran under a tracked connection).
            # ``offline_file_access`` fails CLOSED when any tracked
            # connection to *dst* is live and holds the connection-lifecycle
            # lock across the whole swap so no new connection can appear
            # mid-replace.
            with offline_file_access(dst, what="unlink+move restore of"):
                from hermes_cli.backup import verify_sqlite_integrity
                from hermes_cli.backup_sqlite import _safe_copy_db

                tmp = dst.parent / f".{dst.name}.snap_restore"
                tmp.unlink(missing_ok=True)
                # Copied through SQLite, never byte for byte: a snapshot whose pages sit in its
                # -wal has a main file that alone opens as an empty or unreadable database.
                if not _safe_copy_db(src, tmp) or verify_sqlite_integrity(tmp)["valid"] is not True:
                    tmp.unlink(missing_ok=True)
                    logger.error("Refusing unlink+move restore of %s: no verified copy of %s", dst, src)
                    return False
                tmp.chmod(src.stat().st_mode & widest_mode)
                dst.unlink(missing_ok=True)
                # Drop the destination's sidecars before installing the
                # snapshot. The snapshot is a checkpointed ``sqlite3.backup()``
                # image (see ``_safe_copy_db``) that owns no WAL, so any
                # ``-wal``/``-shm`` still sitting here describes the database we
                # just unlinked — an ungracefully killed gateway leaves them
                # behind, which is exactly when a restore gets run. SQLite
                # replays that foreign WAL over the restored file on the next
                # open and the database comes up "malformed" (or silently
                # resurrects post-snapshot rows). Same reasoning as
                # ``_EXCLUDED_SUFFIXES``, applied to the restore destination.
                for _sidecar_suffix in ("-wal", "-shm", "-journal"):
                    dst.with_name(dst.name + _sidecar_suffix).unlink(missing_ok=True)
                shutil.move(str(tmp), str(dst))
            return True
        except LiveConnectionError as exc2:
            logger.error(
                "Refusing unlink+move restore of %s: %s Close the in-process "
                "database handles (or restart Hermes) and retry.",
                dst, exc2,
            )
            return False
        except (OSError, ValueError) as exc2:  # ValueError: a path the OS cannot represent
            logger.error("Fallback restore also failed for %s -> %s: %s", src, dst, exc2)
            return False


def _restore_snapshot_entry(rel: str, src: Path, dst: Path) -> bool:
    """Publish one quick-snapshot file over ``dst``; False (logged) when refused or failed."""
    try:
        if dst.suffix == ".db":
            # Restore through SQLite backup API so live connections
            # (gateway, dashboard, another CLI session) see the
            # restored data instead of continuing to serve stale
            # cached pages from a replaced inode (issue #65942).
            if not _safe_restore_db(src, dst):
                # Refused, failed, or source failed its integrity check:
                # dst left as it was. Count as a failure, not a restore.
                logger.error("Failed to restore %s: refused or source integrity check failed (see previous log)", rel)
                return False
        elif rel == "auth.json":
            # Refresh tokens for these OAuth providers rotate on use. A historical
            # snapshot can therefore contain a spent pair even though the current
            # auth.json has the live successor. Restore the historical auth state
            # while retaining that live single-use grant under the auth-store lock.
            if not _restore_auth_json(src, dst):
                logger.error("Failed to restore %s safely", rel)
                return False
        elif nixos_manages_config_mode(dst) and dst.is_file():
            # Activation owns the live mode; the snapshot may predate sharing.
            shutil.copyfile(src, dst)
        else:
            shutil.copy2(src, dst)
            if dst.name == "config.yaml":  # the snapshot copy carries the mode it was taken with
                drop_other_access(dst)
            elif dst.name == ".env":  # secrets file: owner-only, as `hermes import` leaves it
                os.chmod(dst, 0o600)
        return True
    except (OSError, PermissionError) as exc:
        logger.error("Failed to restore %s: %s", rel, exc)
        return False


def profile_of_home(home: Path) -> Optional[str]:
    """The profile whose home is exactly *home* (``profile_name_for_home`` also answers for folders below one)."""
    name = profile_name_for_home(home)
    return name if name in ("default", profile_layout_name(home)) else None


def import_command(home: Path, archive: str, *flags: str) -> str:
    """The command that restores *archive* into *home*, as typed in a shell that sets no ``HERMES_HOME``.

    It names the profile, ``default`` too: a bare ``hermes`` follows the saved choice. Under a root that
    ``HERMES_HOME`` set, it names that root as well, or the same name would mean the profile below
    ``~/.hermes``. On Windows, where each shell sets a variable its own way, that part is said in words.
    """
    from hermes_platform.host.facts import os_family
    name = profile_of_home(home)
    argv = ["hermes", "-p", name or "default", "import", archive, *flags]
    root = None if name and _profile_reproduces(home) else str(get_default_hermes_root(home=home) if name else home)
    if os_family() == "win32":
        command = " ".join(arg if re.fullmatch(r"[\w:\\/.~-]+", arg) else f'"{arg}"' for arg in argv)
        command += f" (with HERMES_HOME set to {root})" if root else ""
    else:
        command = (f"HERMES_HOME={shlex.quote(root)} " if root else "") + shlex.join(argv)
    return display_text(command)


def _profile_replaced_by_default(zf: zipfile.ZipFile, home: Path, *, keep_host: bool) -> Optional[str]:
    """The named profile living in *home*, when the archive holds other profiles than the default one.

    ``hermes backup`` packs the default profile at the top and the others below ``profiles/``. Restored
    into a named profile's home, the default one would overwrite it, and its saved copy would land in a
    ``profiles/`` folder below it, where nothing looks for a profile (#181408). ``--keep-host`` replaces
    on purpose, and takes an undo point first.
    """
    name = profile_of_home(home)
    if keep_host or name in (None, "default"):
        return None
    prefix = _detect_prefix(zf)
    members = (archive_parts_or_empty(n.removeprefix(prefix)) for n in zf.namelist())
    return name if any(len(p) == 3 and p[0] == "profiles" and not p[1].startswith(".")
                       and p[2] in _PROFILE_IDENTITY_MARKERS for p in members) else None


def confirm_import(zf: zipfile.ZipFile, home: Path, *, force: bool, keep_host: bool) -> bool:
    """Ask before an import overwrites *home*: False for a no, exit 1 when nobody can answer.

    ``force`` asks nothing, so it cannot agree to replace a named profile with the default one: that is
    refused.
    """
    has_config = (home / "config.yaml").exists()  # config-reader: ok — profile marker for the backup scope (file tooling)
    profile = _profile_replaced_by_default(zf, home, keep_host=keep_host)
    into_default = import_command(get_default_hermes_root(home=home), str(zf.filename))
    if profile:
        warning = (f"This backup holds several profiles. Importing it into '{profile}' overwrites that profile with "
                   f"the default one.\nTo put every profile back in its own place: {into_default}")
        question = f"Overwrite '{profile}' with the default profile? [y/N] "
        if force:
            print(f"\nError: nothing was restored. {warning}")
            sys.exit(1)
    elif (has_config or (home / ".env").exists()) and not force:
        warning = ("Target directory already has Hermes configuration.\n"
                   "Importing will overwrite existing files with backup contents.")
        if (name := profile_of_home(home)) not in (None, "default") and not keep_host:
            # `hermes backup` always packs the default profile on top, also when it is the only one (#181408).
            warning += f"\nIt restores into the profile '{name}'. To restore the default profile instead: {into_default}"
        question = "Continue? [y/N] "
    else:
        return True
    print(f"\nWarning: {warning}\n")
    try:
        answer = input(question).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\nAborted.")
        sys.exit(1)
    if answer in {"y", "yes"}:
        return True
    print("Aborted.")
    return False


def _validate_backup_zip(zf: zipfile.ZipFile) -> tuple[bool, str]:
    """Check that a zip looks like a Hermes backup.

    Returns (ok, reason).
    """
    names = zf.namelist()
    if not names:
        return False, "zip archive is empty"

    # Look for telltale files that a hermes home would have
    markers = {"config.yaml", ".env", "state.db"}
    found = set()
    for n in names:
        # Could be at the root or one level deep (if someone zipped the directory)
        basename = Path(n).name
        if basename in markers:
            found.add(basename)

    if not found:
        return False, (
            "zip does not appear to be a Hermes backup "
            "(no config.yaml, .env, or state databases found)"
        )

    return True, ""


def _detect_prefix(zf: zipfile.ZipFile) -> str:
    """Detect if the zip has a common directory prefix wrapping all entries.

    Some tools zip as `.hermes/config.yaml` instead of `config.yaml`.
    Returns the prefix to strip (empty string if none).
    """
    names = [n for n in zf.namelist() if not n.endswith("/")]
    if not names:
        return ""

    # Find common prefix
    parts_list = [Path(n).parts for n in names]

    # Check if all entries share a common first directory
    first_parts = {p[0] for p in parts_list if len(p) > 1}
    if len(first_parts) == 1:
        prefix = first_parts.pop()
        # Only strip if it looks like a hermes dir name
        if prefix in {".hermes", "hermes"}:
            return prefix + "/"

    return ""


class _Undeclared(ValueError):
    """No installed memory provider declares the path."""


class _LocalState(ValueError):
    """Local state an import never restores, whoever declares it."""


_RERUN_REASON = ("left out because no memory provider installed when this import started declares this path; "
                 "this import installed memory provider plugin{} {}, so running the same import again may restore "
                 "this file")
RERUN_LINE = "Run the same import again; it may restore them."  # the closing line when nothing else failed


def display_text(text: str) -> str:
    """Archive-controlled ``text`` as one terminal line: its tabs, line breaks, other control
    characters and text-direction overrides shown as escapes."""
    return sanitize_command_for_display(text.replace("\t", "\\t").replace("\n", "\\n"), prose=True)


def _profile_reproduces(home: Path) -> bool:
    """Whether a profile name alone reaches ``home`` from a shell that sets no ``HERMES_HOME``: its
    root is the platform default (``home=""`` asks for the root without that variable)."""
    return get_default_hermes_root(home=home).resolve() == get_default_hermes_root(home="").resolve()


def rerun_lines(args: Any, zf: zipfile.ZipFile) -> list[str]:
    """How to run this import again: a POSIX command naming the home it restored into by profile
    (``default`` too, so a saved profile choice cannot redirect it), its flags, and the archive by
    absolute path after ``--``. Without ``--force`` where the import refuses that flag
    (:func:`confirm_import`). On Windows, for a home a profile name alone does not reach (under a
    root ``HERMES_HOME`` set), or when an operand would not show as typed, the instruction and the
    archive path instead."""
    from hermes_platform.host.facts import os_family
    home = get_hermes_home()
    profile = profile_name_for_home(home) if _profile_reproduces(home) else None
    asks = _profile_replaced_by_default(zf, home, keep_host=getattr(args, "keep_host", False))
    flags = [] if asks else ["--force"]
    flags += [flag for attr, flag in (("keep_host", "--keep-host"), ("messaging_off", "--messaging-off"),
                                      ("routines_paused", "--routines-paused")) if getattr(args, attr, False)]
    archive = str(zf.filename)
    argv = ["hermes", "-p", profile or "", "import", *flags, "--", archive]
    if profile and os_family() != "win32" and all(display_text(arg) == arg for arg in argv):
        return [shlex.join(argv)]
    adding = "" if asks else ", adding --force"
    return [f"the same `hermes import` command again{adding}; the archive:", display_text(archive)]


@dataclass(frozen=True)
class ExternalRestoreRoots:
    """Where ``_external/`` members may restore: the paths, relative to the user's home, that the
    memory providers installed on this machine declare in ``backup_paths()``. Built before the
    restore writes anything, so plugins arriving in the archive cannot widen it."""

    home: Path
    roots: frozenset[Path]  # resolved, under ``home``
    hermes_root: Path  # the Hermes home the import restores into; its installation's proxy tokens are never written
    installed: frozenset[str] = frozenset()  # the memory providers installed when the import started
    turned_off: tuple[str, ...] = ()  # those of them in plugins.disabled: not loaded, so their paths are unknown

    def target(self, rel: str) -> Path:
        """The path ``_external/<rel>`` is written to, its folder resolved, so the folder judged is
        the one the file lands in; ``ValueError`` naming why it may not be restored. A proxy token is
        judged first (:class:`_LocalState`), so it is never reported as an undeclared path."""
        try:
            lexical = self.home.joinpath(*normalize_archive_parts(rel))
            target = lexical.parent.resolve() / lexical.name
            inside = target.resolve().is_relative_to(self.home)
            token = inside and external_lands_on_proxy_token(target, self.hermes_root)
        except OSError as exc:  # a folder that cannot be resolved: reported with its own error
            raise ValueError(str(exc)) from exc
        except (RuntimeError, ValueError) as exc:
            raise ValueError("path traversal blocked") from exc
        if not inside:
            raise ValueError("path traversal blocked")
        if token:
            raise _LocalState("a profile's proxy token is never restored")
        if protected_destination(target) and target.is_relative_to(self.hermes_root.resolve()):
            raise _LocalState("local import state is never restored")
        if not any(target.is_relative_to(root) for root in self.roots):
            if self.turned_off:
                names = ", ".join(f"'{display_text(name)}'" for name in self.turned_off)
                raise _Undeclared(f"no memory provider that is turned on declares this path, and {names} "
                                  f"{'are' if len(self.turned_off) > 1 else 'is'} turned off; "
                                  "turn the provider it belongs to back on, then re-run the import")
            raise _Undeclared("no installed memory provider declares this path; "
                              "install the provider, then re-run the import")
        return target

    def plan(self, members: list[str], prefix: str) -> "ExternalPlan":
        """Judge every ``prefix`` (``_external/``) member once, before the restore writes anything."""
        targets: dict[str, Path] = {}
        refused: dict[str, str] = {}
        undeclared: set[str] = set()
        skipped: set[str] = set()
        for member in (m for m in members if m.startswith(prefix)):
            try:
                targets[member] = self.target(member[len(prefix):])
            except _LocalState:
                skipped.add(member)
            except ValueError as exc:
                refused[member] = str(exc)
                if isinstance(exc, _Undeclared):
                    undeclared.add(member)
        return ExternalPlan(self, prefix, targets, refused, frozenset(undeclared), skipped=frozenset(skipped))


@dataclass(frozen=True)
class ExternalPlan:
    """The ``_external/`` members an import restores, each with the path judged for it, and the ones it
    does not with why. The integrity check, ``--keep-host`` and the writer all use this one plan."""

    roots: ExternalRestoreRoots
    prefix: str
    targets: Mapping[str, Path]  # member -> the path it is written to
    refused: Mapping[str, str]  # member -> why it is not restored
    undeclared: frozenset[str] = frozenset()  # refused: no installed memory provider declares them
    skipped: frozenset[str] = frozenset()  # proxy tokens: left out without a warning, as on a plain restore
    rerun: frozenset[str] = frozenset()  # undeclared members a second run of the same import may restore
    arrived: tuple[str, ...] = ()  # memory provider plugin folders this import added

    def refusal(self, member: str, reason: object) -> str:
        """The warning line for ``member``, which the import does not restore for ``reason``."""
        return f"  {display_text(member)}: {reason}"

    def settled(self, errors: list[str]) -> tuple["ExternalPlan", list[str]]:
        """After the restore: when undeclared members were left out and this import added memory
        provider plugin folders, the plan marking those members for a second run of the same import,
        and ``errors`` with their warning lines naming the folders. The folders are told apart on disk,
        as discovery lists them; no plugin is loaded, so nothing the archive brought runs here. The
        next run loads them as on any start: a provider that declares none of the files leaves them
        out again without asking for another run."""
        if not self.undeclared:
            return self, errors
        from plugins.memory import list_memory_provider_names
        arrived = tuple(name for name in list_memory_provider_names() if name not in self.roots.installed)
        if not arrived:
            return self, errors
        reason = _RERUN_REASON.format("s" if len(arrived) > 1 else "", ", ".join(f"'{display_text(n)}'" for n in arrived))
        lines = {self.refusal(m, self.refused[m]): self.refusal(m, reason) for m in self.undeclared}
        return replace(self, rerun=self.undeclared, arrived=arrived), [lines.get(line, line) for line in errors]

    def _turned_off_lines(self) -> list[str]:
        """For left-out files a turned-off provider may own: how to turn each such provider back on. Read
        after the restore, which may have replaced the ``plugins.disabled`` that listed it."""
        if not self.undeclared:
            return []
        from plugins.memory import parked_provider_notice
        return [parked_provider_notice(name) or f"Memory provider '{display_text(name)}' is no longer turned off "
                "in the restored configuration; re-running the import may restore its files."
                for name in self.roots.turned_off]

    def unless_rerun(self, step: Callable[..., None], *args: Any) -> None:
        """Run ``step`` unless the import has to run again; that run does it."""
        if not self.rerun:
            step(*args)

    def incomplete(self, skipped: int, args: Any, zf: zipfile.ZipFile) -> str:
        """The closing lines of an import that did not restore ``skipped`` members: how to run it again
        when this import added memory provider plugins, ending with :data:`RERUN_LINE` when nothing
        else failed."""
        head = f"Import incomplete: {skipped} file(s) were not restored (see Warnings above)."
        if not self.rerun:
            return "\n".join([f"{head} Fix the cause and re-run the import.", *self._turned_off_lines()])
        others = skipped - len(self.rerun)
        plugins = ", ".join(f"'{display_text(name)}'" for name in self.arrived)
        # On an s6 host --keep-host starts the gateway again after each run and pauses it for the next.
        held = "" if getattr(args, "keep_host", False) else ". The gateway service was not started, so it cannot refuse that run"
        return "\n".join([
            f"{head} This import installed memory provider plugin{'s' if len(self.arrived) > 1 else ''} {plugins}; "
            f"running the same import again may restore {len(self.rerun)} of them{held}:",
            *(f"  {line}" for line in rerun_lines(args, zf)),
            f"Fix the cause for the other {others}, then run the same import again; it may restore the "
            f"{len(self.rerun)} left out for now." if others else RERUN_LINE])

    def restorable(self, members: list[str]) -> list[str]:
        """``members`` without the ``_external/`` ones the restore skips."""
        return [m for m in members if not m.startswith(self.prefix) or m in self.targets]

    def confirm(self, member: str) -> Path:
        """The planned path of ``member``, judged again when it is written: ``ValueError`` when it was
        not planned, or its folder no longer resolves to the planned path."""
        planned = self.targets.get(member)
        if planned is None:
            raise ValueError(self.refused.get(member, "not checked before the import started"))
        if self.roots.target(member[len(self.prefix):]) != planned:
            raise ValueError("its folder changed after the import checked it")
        return planned

    def undo_names(self) -> dict[str, Path]:
        """Each planned path under the name an undo point stores its current bytes as: its path
        relative to the home when that name restores to this same path, else the member's own name
        (which the plan resolved to it), e.g. under a declared link to a folder named ``a\\b``."""
        names: dict[str, Path] = {}
        for member, target in self.targets.items():
            name = target.relative_to(self.roots.home).as_posix()
            try:
                same = self.roots.target(name) == target
            except ValueError:
                same = False
            if not same:
                name = "/".join(normalize_archive_parts(member[len(self.prefix):]))
            names.setdefault(self.prefix + name, target)
        return names


def _declared_roots(declared: Any, home: Path) -> set[Path]:
    """A provider's ``backup_paths()`` resolved: each absolute path strictly under ``home`` (never home
    itself: a provider may not claim all of it). ``TypeError`` unless every entry is a path."""
    if isinstance(declared, (str, bytes, Mapping)) or not isinstance(declared, Iterable):
        raise TypeError(f"backup_paths() returned {type(declared).__name__}, not a list of paths")
    paths = [Path(raw).expanduser() for raw in declared]  # TypeError on any entry that is not a path
    return {path.resolve() for path in paths
            if path.is_absolute() and path.resolve() != home and path.resolve().is_relative_to(home)}


def external_restore_roots(has_external: bool) -> ExternalRestoreRoots:
    """Collect the ``backup_paths()`` of every installed memory provider (not only the active one:
    a restore brings back the archive's provider choice, which may differ from this machine's).
    Providers are loaded only when the archive carries ``_external/`` members; one in
    ``plugins.disabled`` stays unloaded and is recorded as turned off."""
    from plugins.memory import list_memory_provider_names, load_memory_provider, memory_provider_turned_off
    home = Path.home().resolve()
    roots: set[Path] = set()
    names = list_memory_provider_names() if has_external else []
    turned_off = tuple(name for name in names if memory_provider_turned_off(name))
    for name in (name for name in names if name not in turned_off):
        try:
            provider = load_memory_provider(name, register_skills=False)
            roots |= _declared_roots(provider.backup_paths(), home) if provider else set()
        except Exception as exc:  # one broken plugin must not block the rest of the restore
            logger.warning("backup_paths() of memory provider %r is not used: %s", name, exc, exc_info=True)
    return ExternalRestoreRoots(home, frozenset(roots), get_hermes_home(), frozenset(names), turned_off)


def result_home(parts: tuple[str, ...]) -> tuple[str, ...] | None:
    """The home (as archive parts, ``()`` for the root) a saved tool result belongs to; None for any other member."""
    start = 2 if parts and parts[0] == "profiles" else 0
    home = parts[start:]
    if len(home) >= 3 and home[0] == "cache" and home[1] in SAVED_TOOL_RESULTS:
        return parts[:start]
    return None


class ResultRestore:
    """Publish databases before saved results. A retained state.db must never receive another home's outputs."""

    def __init__(self, root: Path):
        self.root = root
        self.restored: set[Path] = set()

    def keep_existing(self, parts: tuple[str, ...]) -> bool:
        home = result_home(parts)
        if home is None:
            return False
        db = self.root.joinpath(*home, "state.db")
        return db not in self.restored and db.exists()


def restore_refusal(root: Path, parts: tuple[str, ...]) -> Optional[str]:
    """Why the member at *parts* may not be written below *root*, or None.

    Every destination has to resolve inside the home. The host folders of a terminal sandbox
    (``sandboxes/<backend>/<task>/workspace`` and ``home``) are also its container's ``/workspace``
    and ``/root``: the container can replace any entry there with a link into the home, which still
    resolves inside it, and a restore through that link would put the sandbox's files among Hermes'
    own. So nothing below a task folder is restored through a link. The container cannot reach the
    task folder or anything above it: a link there is the user's own layout and is followed, like
    every other link that stays inside the home.
    """
    home, resolved = root.resolve(), root.joinpath(*parts).resolve()
    if not resolved.is_relative_to(home):
        return "path traversal blocked"
    sandbox = sandbox_location(home.joinpath(*parts), parts)
    if sandbox and resolved != sandbox.task.resolve().joinpath(*sandbox.below):
        return "not restored, a link has replaced part of this sandbox path"
    return None


def _default_new_file_mode() -> Optional[int]:
    """Return the mode ``open(path, "wb")`` gives a file it has to create.

    ``tempfile.mkstemp`` always creates at 0600, so staging an import through a
    temp file would tighten every *newly created* file to owner-only — the same
    hazard ``utils.restore_file_mode`` documents for Docker/NAS volume mounts
    that rely on broader permissions.  The umask can only be read by setting it,
    so this is resolved once per import rather than once per member.  The probe
    installs a *restrictive* mask rather than 0 so that anything another thread
    creates inside the two-syscall window is owner-only, never world-writable.
    Returns ``None`` if the umask cannot be read, in which case the caller
    leaves mkstemp's mode alone.
    """
    try:
        current = os.umask(0o077)
        os.umask(current)
    except OSError:
        return None
    return 0o666 & ~current


_before_member_publish: ContextVar[Callable[[Path, Path], None] | None] = ContextVar("before_member_publish", default=None)


def _extract_member_atomically(
    zf: zipfile.ZipFile,
    member: str,
    target: Path,
    new_file_mode: Optional[int] = None,
    *, content: bytes | None = None,
) -> None:
    """Restore one zip member onto *target* with no truncation window.

    Saved tool results are not flushed one by one: a home holds them by the hundred thousand, a flush
    each turns their restore into most of an hour, and the archive still has them.

    ``open(target, "wb")`` truncates the user's existing file to zero *before*
    any replacement bytes exist.  A Ctrl-C, an ENOSPC, a corrupt member, or a
    crash between the truncate and the write therefore leaves that file empty
    with nothing behind it — during ``hermes import``, which is the
    disaster-recovery path a user reaches for *because* they already lost
    something.  Staging into the target's own directory and publishing with a
    rename means the target only ever moves from its old contents to the
    complete new contents.

    ``atomic_replace`` rather than a bare ``os.replace``: it resolves a
    symlinked target first, so a deployment that links ``config.yaml`` into a
    dotfiles repo keeps the link instead of having it silently swapped for a
    regular file (GitHub #16743), and it falls back to copy/fsync/unlink on
    ``EXDEV``/``EBUSY`` for cross-device and bind-mount installs.  That
    fallback uses ``shutil.copyfile``, which does truncate in place, so on the
    cross-device path the guarantee above degrades to today's behaviour rather
    than improving on it; closing that belongs in ``utils.atomic_replace``,
    where every atomic writer in the repo would benefit, not here.

    Permission bits *and* ownership are carried across the replace so routing
    through mkstemp does not change the file the caller would otherwise have
    produced.  ``os.replace`` swaps in a temp file owned by the *writing* user,
    so without the chown a ``sudo hermes import`` would silently re-own every
    restored file to root — on the disaster-recovery path, and on exactly the
    Docker/NAS installs ``utils.restore_file_owner`` documents.  Both concerns
    delegate to the shared ``utils`` helpers rather than being re-derived here.
    The temp file is removed on any failure so a partial import leaves no
    residue.

    The one bit of the old file *not* carried across is setuid/setgid.  The
    replacement bytes come out of the zip, so preserving those would let an
    archive take over the identity an existing privileged file executes as —
    and unlike the other ``utils`` writers, which re-serialize content this
    process produced, the trust boundary here is an untrusted archive.  The
    mask is applied once, before the temp file is chmod'd, so neither the
    pre-replace ``fchmod`` nor the post-replace restore can re-elevate the
    target.
    """
    info = zf.getinfo(member)
    archive_mode = info.external_attr >> 16 if info.create_system == 3 else 0
    owner, mode = _restored_file_metadata(target, new_file_mode, archive_mode)
    # Truncate the stem: mkstemp adds ~16 characters, and a member already near
    # NAME_MAX would otherwise fail here on a write that used to succeed.
    fd, tmp_name = mkstemp_beside(target, prefix=f".{target.name[:80]}.", suffix=".partial")
    try:
        with os.fdopen(fd, "wb") as dst:
            if mode is not None:
                # Apply the mode to the temp file BEFORE the replace so the
                # target never transits through mkstemp's 0600, and so
                # ``atomic_replace``'s EXDEV/EBUSY ``shutil.copystat`` fallback
                # copies the intended bits rather than 0600.  fchmod is
                # Unix-only; Windows takes the path-based chmod.
                if hasattr(os, "fchmod"):
                    os.fchmod(dst.fileno(), mode)
                else:
                    os.chmod(tmp_name, mode)
            # Stream instead of ``src.read()``: a multi-gigabyte state.db member
            # must not be held in memory in one piece.
            if content is not None:
                dst.write(content)
            else:
                with zf.open(member) as src:
                    shutil.copyfileobj(src, dst)
            dst.flush()
            if target.parent.name not in SAVED_TOOL_RESULTS or target.parent.parent.name != "cache":
                os.fsync(dst.fileno())
        if before := _before_member_publish.get():
            before(Path(tmp_name), target)
        with _memory_store_lock(target):
            real_path = Path(atomic_replace(tmp_name, target))
        _apply_restored_file_metadata(real_path, owner, mode)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _memory_store_lock(target: Path):
    """The memory store's lock when *target* is one of its files, so a save in progress finishes first."""
    if target.parent.name != "memories" or f"{target.name}.lock" not in MEMORY_LOCK_NAMES:
        return nullcontext()
    from tools.memory_tool_store import store_file_lock  # health: allow PLC0415 -- only a restore of memory needs it
    return store_file_lock(target)


def _restored_file_metadata(
    target: Path, new_file_mode: Optional[int], archive_mode: int = 0
) -> tuple[Optional[tuple[int, int]], Optional[int]]:
    """The ``(owner, mode)`` a file restored onto *target* gets: the live file's owner and mode
    (setuid/setgid dropped), or no owner and *new_file_mode* plus the archive's execute bits when
    there is no live file. Read it before the replace."""
    # ``preserve_file_mode`` returns None when the target does not exist (or
    # cannot be stat'd), in which case the umask-derived create-mode applies —
    # the same shape as ``atomic_yaml_write``'s ``create_mode`` fallback.
    return preserve_file_owner(target), restored_file_mode(preserve_file_mode(target), new_file_mode, archive_mode)


def _apply_restored_file_metadata(path: Path, owner: Optional[tuple[int, int]], mode: Optional[int]) -> None:
    """Put :func:`_restored_file_metadata`'s result on the replaced file."""
    # Owner first, mode second — the ordering ``atomic_yaml_write`` uses,
    # because chown drops setuid/setgid and a mode restore that ran first
    # would be partly undone.  Here ``mode`` no longer carries those bits,
    # so the two agree: neither step can re-elevate the restored file.
    restore_file_owner(path, owner)
    restore_file_mode(path, mode)


def _count_session_rows(path: Path) -> Optional[tuple[int, int]]:
    """Return ``(sessions, messages)`` stored in the session database *path*.

    Read-only and best effort.  ``None`` means "unknown" — a missing file, a
    database that is not a Hermes session store, or one that cannot be read.
    Callers must never read ``None`` as "zero rows": acting on an unreadable
    database would mask the very loss this count exists to surface.  Same
    contract as :func:`_count_cron_jobs`.
    """
    if not path.is_file():
        return None
    admin = open_store_admin(path)
    return None if isinstance(admin, AdminUnsupported) else admin.session_row_counts()


def _count_kanban_rows(path: Path) -> Optional[tuple[int, int]]:
    """Return ``(tasks, task_events)`` stored in a Kanban database *path*.

    Read-only and best effort. ``None`` keeps the import's existing fail-open
    behavior for SQLite files whose schema is not a Kanban board.
    """
    if not path.is_file():
        return None
    try:
        conn = sqlite3.connect(read_only_db_uri(path), uri=True)  # health: allow HX015 -- read-only row count of an import target, closed before the restore writes
    except sqlite3.Error:
        return None
    try:
        tasks = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
        events = conn.execute("SELECT COUNT(*) FROM task_events").fetchone()[0]
        return int(tasks), int(events)
    except (sqlite3.Error, TypeError, ValueError):
        return None
    finally:
        conn.close()


def _print_replaced_data_warnings(
    db_shrunk: list[tuple[str, tuple[int, int], tuple[int, int]]],
    kanban_shrunk: list[tuple[str, tuple[int, int], tuple[int, int]]],
    recovery_hint: Callable[[], str],
) -> None:
    """Report overwritten session and Kanban history without blocking an older restore."""
    # The backup predates work that is now overwritten. Say so: the reported
    # incident was twelve sessions disappearing with nothing logged anywhere
    # (issue #100960); a Kanban board loses cards the same way (#137157).
    for rows, title, units in (
        (db_shrunk, "Session data", ("session(s)", "message(s)")),
        (kanban_shrunk, "Kanban board data", ("task(s)", "event(s)")),
    ):
        if not rows:
            continue
        print(f"\n  ⚠ {title} replaced by older backup contents:")
        for rel, before, after in rows:
            print(f"    {rel}: {before[0]} {units[0]} / {before[1]} {units[1]} -> {after[0]} / {after[1]}")
        print(f"    Anything recorded after the backup was taken is not in it. {recovery_hint()}")


def _secure_restored_file(target: Path) -> None:
    """Tighten a restored secret file to 0600. The sent-message index gets the mode and owner the gateway's own
    writes give it; a file of that name outside a ``state`` folder is not the index."""
    from gateway.rich_sent_store import INDEX_FILENAME, claim_index_mode
    if target.name != INDEX_FILENAME:
        os.chmod(target, 0o600)
    elif target.parent.name == "state":
        os.chmod(target, claim_index_mode(str(target)))


def _import_db_member(
    zf: zipfile.ZipFile,
    member: str,
    target: Path,
    new_file_mode: Optional[int] = None,
    count_staged: Optional[Callable[[Path], Any]] = None,
) -> Any:
    from gateway.runtime_ownership import OwnershipConflict, exclusive_maintenance
    try:
        with exclusive_maintenance([target.absolute().parent, target.resolve().parent]):
            return _import_db_member_exclusive(zf, member, target, new_file_mode, count_staged)
    except OwnershipConflict as exc:
        raise OSError(str(exc)) from exc


def _import_db_member_exclusive(
    zf: zipfile.ZipFile,
    member: str,
    target: Path,
    new_file_mode: Optional[int] = None,
    count_staged: Optional[Callable[[Path], Any]] = None,
) -> Any:
    """Publish a SQLite ``.db`` member onto *target* without replacing its inode.

    ``_extract_member_atomically`` publishes with a rename.  For an ordinary
    file that is the safest write available; for a live SQLite database it is
    the #65942 / #90950 corruption class.  A gateway, dashboard, or WebUI
    process holding the database open keeps its descriptor on the now-unlinked
    inode: it goes on serving pre-import pages and writing sessions that no
    other process will ever see, and any sidecar WAL left beside the new file
    describes the database that was just unlinked.  Nothing fails, so nothing
    is reported — the sessions simply are not there afterwards (issue #100960).

    ``hermes import`` is the disaster-recovery path, so that failure mode lands
    on users who have already lost something once.  Route the member through
    the same ``_safe_restore_db`` page copy that ``/backup snapshot restore`` has used
    since #65942: the live inode is preserved, every open connection converges
    on the imported data, and the sidecars are handled there.

    Raises ``OSError`` when the database could not be replaced safely, so the
    caller reports a skipped file instead of counting a silent success. Returns
    ``count_staged`` applied to the restored copy (the archive's bytes, not the
    live file a writer may have refilled since); ``None`` without a counter or
    when no live database was replaced.
    """
    if not target.exists():
        # "Missing" is not "unheld": a gateway or dashboard that had the database open when it
        # was unlinked still writes the deleted inode (the ``(deleted)`` fingerprint of #90950).
        # Publishing a fresh inode here re-creates the same split brain the branch below exists
        # to prevent, so refuse and name the holders instead (#110179).
        holders = _foreign_db_holder_pids(target)
        if holders:
            raise OSError(
                f"{target.name} was deleted but is still open in PID(s) "
                f"{', '.join(str(pid) for pid in sorted(holders))}; publishing a new file would "
                "leave them writing an invisible database. Stop those processes and re-run the import."
            )
        _extract_member_atomically(zf, member, target, new_file_mode)
        return None

    # The database keeps its own mode/ownership: the bytes come from the
    # archive but the file does not, so the archive has no say in either.
    mode = preserve_file_mode(target)
    owner = preserve_file_owner(target)

    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name[:80]}.", suffix=".dbimport"
    )
    try:
        with os.fdopen(fd, "wb") as dst:
            # Stream: a multi-gigabyte state.db member must not be held in
            # memory in one piece.
            with zf.open(member) as src:
                shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
        if not _safe_restore_db(Path(tmp_name), target):
            from hermes_cli.backup import verify_sqlite_integrity

            # Re-check only on failure so the user gets the real cause; the
            # detailed integrity message was already logged by _safe_restore_db.
            if not verify_sqlite_integrity(Path(tmp_name))["valid"]:
                raise OSError(
                    "the archived database failed its integrity check; the existing "
                    "database was left untouched."
                )
            raise OSError(
                "live-safe restore refused or failed; the existing database was "
                "left untouched. Stop the gateway/dashboard processes holding it "
                "open and re-run the import."
            )
        restore_file_owner(target, owner)
        restore_file_mode(target, mode)
        return count_staged(Path(tmp_name)) if count_staged else None
    finally:
        # The staged count opens the copy read-only, which can leave its own -shm beside it.
        for leftover in (tmp_name, f"{tmp_name}-wal", f"{tmp_name}-shm"):
            try:
                os.unlink(leftover)
            except OSError:
                pass


def _get_config_path_value(data: dict[str, Any], dotted: tuple[str, ...]) -> Any:
    node: Any = data
    for key in dotted:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node


def _set_config_path_value(data: dict[str, Any], dotted: tuple[str, ...], value: Any) -> None:
    node = data
    for key in dotted[:-1]:
        child = node.get(key)
        if not isinstance(child, dict):
            child = {}
            node[key] = child
        node = child
    node[dotted[-1]] = value


def _count_cron_jobs(path: Path) -> Optional[int]:
    """Return the number of cron jobs stored in ``path``.

    The canonical on-disk shape is ``{"jobs": [...]}`` (see ``cron/jobs.py``).
    A legacy bare-list shape (``[...]``) is also honoured.

    Returns:
        The job count for any *valid, readable* JSON document, or ``None`` if
        the file is missing or cannot be parsed. ``None`` means "unknown" —
        callers must not treat it as "zero jobs", because acting on an
        unreadable file could mask a real corruption the user needs to see.
    """
    if not path.is_file():
        return None
    try:
        # utf-8-sig: same dialect as cron/jobs.load_jobs — Windows editors
        # may leave a UTF-8 BOM that plain utf-8 json.load rejects. Without
        # it a BOM'd jobs.json counts as "unreadable" (None) and the
        # post-update cron-loss auto-restore safety net silently disables.
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(data, dict):
        jobs = data.get("jobs", [])
        return len(jobs) if isinstance(jobs, list) else None
    if isinstance(data, list):
        return len(data)
    return None
