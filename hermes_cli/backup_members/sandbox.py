"""The files of a terminal sandbox in a backup and a restore.

``sandboxes/<backend>/<task>/workspace`` and ``home`` are also the container's ``/workspace`` and ``/root``. A
running container can put a link in place of any entry there between the moment a file is listed or checked
and the moment it is opened, so these files are only used through a folder that is held open.
"""

from __future__ import annotations

import os
import secrets
import shutil
import stat
import time
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import NamedTuple

from hermes_cli.backup_members.folder import HeldFolder, held_folder
from hermes_cli.backup_staging import staged_backup_file
from hermes_cli.home_data_layout import profile_root_entry

_DB_SIDECARS = ("-wal", "-journal", "-shm")
_WAL_HEADER_BYTES = 32
_DB_COPY_WAITS = (0.05, 0.1, 0.2, 0.4)  # a transaction in the sandbox usually ends within these


class SandboxLocation(NamedTuple):
    task: Path  # the task folder: the container reaches neither it nor anything above it
    below: tuple[str, ...]


def sandbox_location(path: Path, parts: tuple[str, ...]) -> SandboxLocation | None:
    """Where *path*, the entry *parts* of a Hermes home, lies in a sandbox's task folder; None for any other entry.

    Matched case-folded: on a case-insensitive volume ``Sandboxes/`` IS that folder.
    """
    folded = tuple(part.casefold() for part in parts)
    depth = 5 if folded[:1] == ("profiles",) else 3  # [profiles/<name>/]sandboxes/<backend>/<task>/
    if profile_root_entry(folded) != "sandboxes" or len(parts) <= depth:
        return None
    return SandboxLocation(path.parents[len(parts) - depth - 1], parts[depth:])


def add_sandbox_file(zf: zipfile.ZipFile, location: SandboxLocation, arcname: str) -> None:
    """``zf.write()`` for a file of a sandbox."""
    *folders, name = location.below
    with held_folder(location.task, tuple(folders)) as folder, folder.open(name) as src:
        found = os.fstat(src.fileno())
        info = zipfile.ZipInfo(arcname, time.localtime(found.st_mtime)[:6])
        info.external_attr = (found.st_mode & 0xFFFF) << 16
        info.compress_type = zf.compression
        info.file_size = found.st_size
        with zf.open(info, "w") as dst:
            shutil.copyfileobj(src, dst)


def _is_copy(folder: HeldFolder, name: str, copy: Path) -> bool:
    """Whether *copy* still holds what *name* does, or neither exists.

    Of a write-ahead log only the header counts, which is new each time the log starts over. Until then commits
    may go on, over old frames too, and SQLite reads up to the last whole one.
    """
    try:
        live = folder.open(name)
    except FileNotFoundError:
        return not copy.exists()
    with live:
        if not copy.exists():
            return False
        with copy.open("rb") as copied:
            if name.endswith("-wal"):
                return live.read(_WAL_HEADER_BYTES) == copied.read(_WAL_HEADER_BYTES)
            while chunk := copied.read(1 << 20):
                if live.read(len(chunk)) != chunk:
                    return False
        return not live.read(1)


def _copy_db(folder: HeldFolder, name: str, copy: Path) -> tuple[bool, bool]:
    """Copy a database and its sidecars: ``(the copies belong together, no transaction was open)``.

    SQLite's locks are out of reach here. Instead every file is read again once all are copied: when nothing
    differs, the copies are what the disk held at the moment in between, as after a power loss, and SQLite can
    tell what of that was committed. File times alone do not show a change, two writes can share one clock tick;
    they do show one that was undone before the second read.
    """
    def version() -> tuple[int, int, int] | None:
        found = folder.stat(name)
        return found and (found.st_ino, found.st_mtime_ns, found.st_size)

    before = version()
    copies = {name + suffix: copy.with_name(copy.name + suffix) for suffix in ("", "-wal", "-journal")}
    for source, target in copies.items():
        target.unlink(missing_ok=True)
        with suppress(FileNotFoundError), folder.open(source) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    if not copy.exists():
        raise FileNotFoundError(f"{name} is gone")
    together = all(_is_copy(folder, source, target) for source, target in copies.items()) and before == version()
    # SQLite reads a journal whose first byte is set as one to roll back, which a read-only snapshot refuses.
    with suppress(FileNotFoundError), copies[f"{name}-journal"].open("rb") as journal:
        return together, journal.read(1) in (b"", b"\0")
    return together, True


@contextmanager
def sandbox_db_copy(location: SandboxLocation, stage_dir: Path) -> Iterator[Path]:
    """A private copy of a sandbox's database, for a snapshot: SQLite opens a database and its sidecars by path."""
    *folders, name = location.below
    with staged_backup_file(stage_dir, "snapshot.db") as copy:
        with held_folder(location.task, tuple(folders)) as folder:
            for wait in (*_DB_COPY_WAITS, None):
                together, idle = _copy_db(folder, name, copy)
                if together and idle or wait is None:
                    break
                time.sleep(wait)
        if not together:
            raise OSError(f"{name} kept changing while it was copied")
        yield copy


def restore_sandbox_member(zf: zipfile.ZipFile, member: str, location: SandboxLocation, new_file_mode: int | None,
                           *, private: bool) -> None:
    """Write one archive member to its place in a sandbox: staged beside it, then renamed over it.

    A file already there gives the new one its owner and mode, as elsewhere in a restore. No Hermes process has a
    database of a sandbox open, so one is an ordinary file here; the sidecars of the database it replaces go,
    because SQLite would replay them over the restored one.
    """
    info = zf.getinfo(member)
    *folders, name = location.below
    location.task.mkdir(parents=True, exist_ok=True)
    staged = f".{secrets.token_hex(8)}.partial"
    aside: list[str] = []
    with held_folder(location.task, tuple(folders), create=True) as folder:
        kept = folder.stat(name)
        if kept is not None and not stat.S_ISREG(kept.st_mode):
            kept = None
        if private:
            mode = 0o600
        elif kept is not None:
            mode = stat.S_IMODE(kept.st_mode) & ~(stat.S_ISUID | stat.S_ISGID)
        else:
            execute = info.external_attr >> 16 & 0o111 if info.create_system == 3 else 0
            mode = new_file_mode and new_file_mode | (execute & (new_file_mode >> 2))
        try:
            with folder.create(staged) as dst:
                folder.check()
                with zf.open(member) as src:
                    shutil.copyfileobj(src, dst)
                dst.flush()
                if os.name != "nt":
                    if kept is not None:
                        with suppress(OSError):
                            os.fchown(dst.fileno(), kept.st_uid, kept.st_gid)
                    if mode is not None:
                        os.fchmod(dst.fileno(), mode)
                os.fsync(dst.fileno())
                if name.endswith(".db"):  # while the staged file is open: see folder.py on Windows
                    for suffix in _DB_SIDECARS:
                        with suppress(FileNotFoundError):
                            folder.replace(name + suffix, staged + suffix)
                            aside.append(suffix)
            folder.replace(staged, name)
        except BaseException:
            for suffix in aside:  # the old database is still there and needs them
                with suppress(OSError):
                    folder.replace(staged + suffix, name + suffix)
            with suppress(OSError):
                folder.unlink(staged)
            raise
        for suffix in aside:
            with suppress(OSError):
                folder.unlink(staged + suffix)


def remove_sandbox_file(location: SandboxLocation) -> None:
    *folders, name = location.below
    with held_folder(location.task, tuple(folders)) as folder:
        folder.unlink(name)
