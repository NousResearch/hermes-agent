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


def _copy_db(folder: HeldFolder, name: str, copy: Path) -> tuple[bool, bool]:
    """Copy a database and its sidecars: ``(the database did not change meanwhile, no transaction was open)``."""
    def version() -> tuple[int, int, int] | None:  # by name: another file may have taken the place of the one read
        found = folder.stat(name)
        return found and (found.st_ino, found.st_mtime_ns, found.st_size)

    before = version()
    with folder.open(name) as src, copy.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    for suffix in ("-wal", "-journal"):
        sidecar = copy.with_name(copy.name + suffix)
        sidecar.unlink(missing_ok=True)
        with suppress(FileNotFoundError), folder.open(name + suffix) as src, sidecar.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    unchanged = before == version()
    journal = copy.with_name(f"{copy.name}-journal")
    # SQLite reads a journal whose first byte is set as one to roll back, which a read-only snapshot refuses.
    with suppress(FileNotFoundError), journal.open("rb") as copied:
        return unchanged, copied.read(1) in (b"", b"\0")
    return unchanged, True


@contextmanager
def sandbox_db_copy(location: SandboxLocation, stage_dir: Path) -> Iterator[Path]:
    """A private copy of a sandbox's database, for a snapshot: SQLite opens a database and its sidecars by path."""
    *folders, name = location.below
    with staged_backup_file(stage_dir, "snapshot.db") as copy:
        with held_folder(location.task, tuple(folders)) as folder:
            for wait in (*_DB_COPY_WAITS, None):
                unchanged, idle = _copy_db(folder, name, copy)
                if unchanged and idle or wait is None:
                    break
                time.sleep(wait)
        if not unchanged:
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
        folder.check()
        folder.unlink(name)
