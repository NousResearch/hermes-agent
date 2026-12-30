"""The session store's files in a backup archive: the order they are copied and restored in, the rows a live store held
before an import, which files stay as they are once the store's ``state.db`` was refused, and what a quick snapshot of
it weighs and may replace.

A sqlite-v2 store is three files (``state.db``, ``payloads.db``, ``projections.db``), written by the provider the
home's ``config.yaml`` names.
"""

from __future__ import annotations

import logging
import zipfile
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path

from hermes_cli.archive_safe import archive_parts_or_empty
from hermes_cli.backup_restore import ResultRestore, _count_session_rows, result_home
from hermes_cli.backup_restore import owner_store_admin  # not used here: ``hermes_cli.backup`` imports it from this module
from hermes_constants import archived_tombstone_name

logger = logging.getLogger("hermes_cli.backup")

# A sqlite-v2 store's files beside its state.db: the message bodies and the search index.
STORE_SIDE_FILES = ("payloads.db", "projections.db")


def store_copy_order(names: list[str]) -> list[str]:
    """One folder's files in the order they are copied. Those of a sqlite-v2 store end with its bodies, so none a
    record names is missed; any other folder keeps the order it was listed in."""
    if "payloads.db" not in names:
        return names
    return sorted(names, key=lambda name: {"state.db": 1, "payloads.db": 2}.get(name, 0))


def snapshot_entry_size(path: Path, rel_name: str) -> int:
    """The bytes the quick-snapshot entry *rel_name* copies from *path*. The store is one item: its copy brings a
    sqlite-v2 store's two other files along, so they count too."""
    size = path.stat().st_size
    if rel_name == "state.db":
        size += sum(extra.stat().st_size for name in STORE_SIDE_FILES if (extra := path.with_name(name)).is_file())
    return size


def refuse_other_store(meta: dict, snap_dir: Path, home: Path) -> bool:
    """True, with the reason logged, when the snapshot in *snap_dir* was taken on the other session store."""
    if not snapshot_of_other_store(meta.get("files", {}), snap_dir, home):
        return False
    logger.error("Snapshot %s was taken on the other session store; nothing was restored. Change this profile's "
                 "store first with `hermes sessions migrate-store` (or its --rollback)", snap_dir.name)
    return True


def snapshot_of_other_store(files, snap_dir: Path, home: Path) -> bool:
    """Whether the snapshot would leave the home's store under the other provider: its state.db and config.yaml belong to
    a profile that was later migrated, or taken back."""
    from persistence.sqlite_v2.migrate._preflight import application_id, is_v2
    from persistence_assembly import configured_provider

    live = home / "state.db"
    if not live.is_file() or application_id(live) is None or not {"state.db", "config.yaml"} & set(files):
        return False  # no store in use, or an empty file that the snapshot is to repair
    snap_v2 = is_v2(snap_dir / "state.db") if "state.db" in files else configured_provider(snap_dir) == "sqlite-v2"
    return snap_v2 != is_v2(live)


# The order of a home's files when its archived or its live store is sqlite-v2; every other member keeps the archive's.
# A store is written by the provider its config.yaml names, a sqlite-v2 state.db needs a payloads.db to
# exist, and restoring state.db drops projections.db: config goes first; a missing payloads.db lands
# before state.db so restore accepts it, while an existing payloads.db waits until after state.db so a
# refused state.db never truncates live >64 KB messages; projections.db goes after state.db too.
_IMPORT_ORDER = {"config.yaml": 0, "state.db": 2, "projections.db": 3}


class StoreImport:
    """The sqlite-v2 stores one import reads or replaces below ``root``. A home with the current store on both sides
    is none of them: its files are imported in the archive's order and counted as they are replaced.
    Members under ``external_prefix`` restore outside the home. ``keep_host`` (the keep-host policy or None),
    ``live_here`` (the records of this host's live profiles) and ``results`` decide which members stay out."""

    def __init__(self, root: Path, prefix: str, external_prefix: str,
                 keep_host, live_here: set[str], results: ResultRestore):
        self.root = root
        self.prefix = prefix
        self.external_prefix = external_prefix
        self.keep_host = keep_host
        self.live_here = live_here
        self.results = results
        self._homes: set[Path] = set()
        self._counts: dict[Path, tuple[int, int] | None] = {}
        self._refused_dirs: set[Path] = set()

    def _rel(self, member: str) -> str:
        return member[len(self.prefix):] if self.prefix and member.startswith(self.prefix) else member

    def left_out(self, rel: str, parts: tuple[str, ...]) -> bool:
        """Whether the import skips the member ``rel``, whose path below the root is ``parts``."""
        from hermes_cli.backup import _import_skipped

        return _import_skipped(rel, self.root) or (self.keep_host is not None and self.keep_host.skips(parts)) or (
            archived_tombstone_name(parts) in self.live_here or self.results.keep_existing(parts))

    def ordered(self, zf: zipfile.ZipFile, members: list[str]) -> list[str]:
        """``members`` in the order they are imported, once the live rows of their sqlite-v2 stores are counted."""
        self._scan(zf, members)
        return sorted(members, key=self._member_order)

    def _scan(self, zf: zipfile.ZipFile, members: Iterable[str]) -> None:
        """Find the sqlite-v2 stores among ``members`` and count their live state.db rows, before the import writes
        config.yaml: that can switch the configured provider and make the live file unreadable under the new one."""
        by_target = {self.root.joinpath(*parts): member for member in members
                     if not member.startswith(self.external_prefix)
                     and (parts := archive_parts_or_empty(self._rel(member)))}
        for target, member in by_target.items():
            if target.name != "state.db" or not self._is_sqlite_v2(zf, by_target, target.parent):
                continue
            self._homes.add(target.parent)
            rel = self._rel(member)
            if (not self.left_out(rel, archive_parts_or_empty(rel))
                    and target.resolve().is_relative_to(self.root.resolve())):
                self._counts[target] = _count_session_rows(target)

    @staticmethod
    def _is_sqlite_v2(zf: zipfile.ZipFile, by_target: dict[Path, str], home: Path) -> bool:
        """Whether ``home``'s store is sqlite-v2, in the archive or on this host."""
        from hermes_cli.backup import _ZIP_MEMBER_READ_ERRORS
        from persistence_assembly import configured_provider

        if home / "payloads.db" in by_target or configured_provider(home) == "sqlite-v2":
            return True
        config = by_target.get(home / "config.yaml")
        # Only the order depends on the answer, so the name anywhere in the file is enough. The import itself reports
        # a member it cannot read.
        with suppress(OSError, *_ZIP_MEMBER_READ_ERRORS):
            return config is not None and b"sqlite-v2" in zf.read(config)
        return False

    def rows_before(self, target: Path) -> tuple[int, int] | None:
        """The ``(sessions, messages)`` the database ``target`` holds before its member is written."""
        return self._counts[target] if target in self._counts else _count_session_rows(target)

    def _member_order(self, member: str) -> tuple[bool, int]:
        """Sort key of the members: saved results last, and a sqlite-v2 store's files by ``_IMPORT_ORDER``."""
        parts = archive_parts_or_empty(self._rel(member))
        target = self.root.joinpath(*parts)
        rank = 1
        if parts and not member.startswith(self.external_prefix) and target.parent in self._homes:
            rank = 3 if target.name == "payloads.db" and target.exists() else _IMPORT_ORDER.get(target.name, 1)
        return (result_home(parts) is not None, rank)

    def failed(self, target: Path, exc: BaseException) -> BaseException:
        """Note that ``target`` could not be written, for ``refusal``, and return ``exc`` for the import's report."""
        if target.name == "state.db" and target.parent in self._homes:
            self._refused_dirs.add(target.parent)
        return exc

    def refusal(self, target: Path) -> str | None:
        """Why ``target`` stays as it is after its store's state.db was refused, or None."""
        if target.name in STORE_SIDE_FILES and target.parent in self._refused_dirs:
            return "skipped because state.db was refused; existing database left untouched."
        return None
