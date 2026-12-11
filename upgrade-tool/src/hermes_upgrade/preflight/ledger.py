"""Read quiescent ledger stores, isolating WAL/rollback recovery from the installation."""

import os
import shutil
import sqlite3
import stat
import tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from hermes_upgrade.engine.home import SIDECARS, Installation


def _version(path: Path) -> tuple[int, int, int, int]:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"not a regular ledger file: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _files(main: Path) -> dict[str, tuple[int, int, int, int]]:
    files = {"": _version(main)}
    for suffix in SIDECARS:
        try:
            files[suffix] = _version(Path(str(main) + suffix))
        except FileNotFoundError:
            continue
    return files


def _outside(installation: Installation) -> Path:
    def checked(directory: Path) -> Path:
        target = directory.resolve(strict=True)
        if any(target.is_relative_to(h.path) for h in installation.homes):
            raise ValueError(f"select a temporary directory outside the installation instead of {target}")
        return target

    # gettempdir() may try creating a file *while discovering* its default. Check configured
    # candidates first; never let tempfile use a caller-supplied path inside the installation.
    if tempfile.tempdir is not None:
        return checked(Path(os.fsdecode(tempfile.tempdir)))
    for name in ("TMPDIR", "TEMP", "TMP"):
        if directory := os.getenv(name):
            return checked(Path(directory))
    return checked(Path(tempfile.gettempdir()))


@contextmanager
def reader(path: Path, installation: Installation) -> Iterator[sqlite3.Connection]:
    """After a clear OS probe, read immutable clean data or a read-only private copy including sidecars."""
    main = path.resolve(strict=True)
    files = _files(main)
    if not any(s in files and files[s][2] for s in ("-wal", "-journal")):
        with closing(sqlite3.connect(main.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            yield db
        return
    with tempfile.TemporaryDirectory(dir=_outside(installation), prefix="hermes-upgrade-ledger-") as name:
        private = Path(name) / "ledger.db"
        for suffix in files:
            shutil.copyfile(Path(str(main) + suffix), Path(str(private) + suffix))
        if _files(main) != files:
            raise ValueError("ledger changed during copying")
        if "-wal" in files and files["-wal"][2]:
            # SQLite silently ignores invalid WAL headers, which would expose stale main-file rows.
            with Path(str(private) + "-wal").open("rb") as wal:
                header = wal.read(32)
            if len(header) != 32 or header[:4] not in {b"7\x7f\x06\x82", b"7\x7f\x06\x83"}:
                raise ValueError("uncheckpointed data has an invalid WAL header")
        with closing(sqlite3.connect(private.as_uri() + "?mode=ro", uri=True)) as db:
            yield db
