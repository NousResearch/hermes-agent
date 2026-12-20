"""Each home's record of its own imports, ``<home>/backups/imports.json``.

The dashboard holds the record lock from admission through spawn and registration. Its child
checks the registered process identity under that same lock before restoring anything. A direct
CLI import registers itself. Both record the undo point and exit code. ``backups/`` is never
backed up, and an import skips any ``backups/imports.json`` an archive carries
(``backup._import_skipped``), so no import replaces the record of the home it runs in.

The dashboard reads it to answer what one process's memory cannot (``web_routers/ops.py``,
``web_routers/actions.py``): whether an import is still running after the dashboard restarted, how
a given import ended, and whether an undo point is still the one to go back to. An import that
dies without finishing leaves an entry that is neither live nor finished: interrupted.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Optional

from gateway.status import get_process_start_time
from hermes_cli._subprocess_compat import pid_exists_stdlib
from hermes_cli.auth import _file_lock
from hermes_constants import get_hermes_home
from utils.files import atomic_json_write

RECORD_NAME = "imports.json"
_KEPT = 20
UNFINISHED_MARKER = ".transfer-unfinished"
_LOCK_NAME = "imports.lock"


def protected_destination(target: Path) -> bool:
    """Neither ordinary nor provider restores may publish over local import state."""
    if target.name.casefold() not in {RECORD_NAME, _LOCK_NAME, UNFINISHED_MARKER}:
        return False
    parent = target.parent.resolve() if target.is_absolute() else target.parent
    return parent.name.casefold() == "backups"


def record_lock(home: Path):
    return _file_lock(home / "backups" / _LOCK_NAME, threading.local(), 10, "Import record busy")


@dataclass(frozen=True)
class ImportEntry:
    action_id: Optional[str]
    pid: int
    start_time: Optional[int]
    keep_host: bool
    undo_archive: Optional[str] = None
    exit_code: Optional[int] = None
    source: Optional[str] = None
    plain_restore_started: bool = False
    #: ``"profiles"``: agents added beside this machine's own (``web_routers/transfer.py``), which
    #: replaces nothing; ``result`` then holds what it created, so its undo removes exactly those.
    kind: Optional[str] = None
    result: Optional[dict[str, Any]] = None

    @classmethod
    def parse(cls, raw: Any) -> Optional[ImportEntry]:
        if not isinstance(raw, dict) or not isinstance(raw.get("pid"), int):
            return None
        optional = {"action_id": str, "start_time": int, "undo_archive": str, "exit_code": int, "source": str,
                    "kind": str, "result": dict}
        if any(raw.get(key) is not None and not isinstance(raw[key], kind) for key, kind in optional.items()):
            return None
        return cls(raw.get("action_id"), raw["pid"], raw.get("start_time"), bool(raw.get("keep_host")),
                   raw.get("undo_archive"), raw.get("exit_code"), raw.get("source"),
                   bool(raw.get("plain_restore_started", True)),  # older records cannot rule out partial writes
                   raw.get("kind"), raw.get("result"))

    @property
    def finished(self) -> bool:
        return self.exit_code is not None

    def live(self) -> bool:
        """Still running: not finished, and its process is the one registered."""
        if self.finished:
            return False
        if self.start_time is None:
            return pid_exists_stdlib(self.pid)
        return get_process_start_time(self.pid) == self.start_time

    def may_replace(self) -> bool:
        started = self.undo_archive is not None if self.keep_host else self.plain_restore_started
        return started or self.live()

    def status(self) -> dict[str, Any]:
        """The action-status fields this entry answers on its own."""
        live = self.live()
        return {"action_id": self.action_id, "running": live, "exit_code": self.exit_code,
                "interrupted": not live and not self.finished, "undo_archive": self.undo_archive}


def record_path(home: Path) -> Path:
    return home / "backups" / RECORD_NAME


def read_record(home: Path) -> tuple[ImportEntry, ...]:
    """The home's entries, oldest first; a missing or unreadable record has none."""
    try:
        raw = json.loads(record_path(home).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return ()
    entries = (ImportEntry.parse(item) for item in raw) if isinstance(raw, list) else ()
    return tuple(entry for entry in entries if entry is not None)


def find(home: Path, action_id: str) -> Optional[ImportEntry]:
    return next((entry for entry in reversed(read_record(home)) if entry.action_id == action_id), None)


def running(home: Path) -> Optional[ImportEntry]:
    return next((entry for entry in reversed(read_record(home)) if entry.live()), None)


def _same_archive(left: Optional[str], right: str) -> bool:
    return left is not None and os.path.realpath(left) == os.path.realpath(right)


def undo_superseded(home: Path, archive: str) -> bool:
    """True when *archive* is an undo point this home took and a later import replaced what it
    undoes. A stopped import that never reached the write phase replaces nothing."""
    entries = read_record(home)
    if not any(_same_archive(entry.undo_archive, archive) for entry in entries):
        return False
    latest = next((entry for entry in reversed(entries) if entry.may_replace()), None)
    if latest is None or _same_archive(latest.undo_archive, archive):
        return False
    # Only continue the same incomplete restore, never a completed undo or an older source.
    if latest.keep_host and latest.exit_code != 0 and not latest.live() and _same_archive(latest.source, archive):
        try:
            pending = (home / "backups" / UNFINISHED_MARKER).read_text(encoding="utf-8-sig").strip()
        except (OSError, ValueError):
            return True
        return not _same_archive(latest.undo_archive, pending)
    return True


def _undo_outstanding(entry: ImportEntry) -> bool:
    """A copy of agents (``kind="profiles"``) with an agent its Undo has not removed: its entry is
    that Undo's only record, so it is never pruned like replacement history."""
    if entry.kind != "profiles" or not isinstance(entry.result, dict):
        return False
    undone = {str(name) for name in entry.result.get("undone") or []}
    return any(isinstance(item, dict) and str(item.get("name")) not in undone
               for item in entry.result.get("created") or [])


def _write(home: Path, entries: list[ImportEntry]) -> None:
    # A burst of direct CLI starts must not evict an active dashboard reservation, nor the record a
    # copy of agents still needs for its Undo.
    retained = [entry for entry in entries[:-_KEPT] if entry.live() or _undo_outstanding(entry)] + entries[-_KEPT:]
    atomic_json_write(record_path(home), [asdict(entry) for entry in retained])


def register_in_process(home: Path, action_id: str, kind: str) -> None:
    """An operation this dashboard runs itself (no child): live while this process runs and it has no
    exit code, so it holds the one-import-at-a-time reservation. Call under :func:`record_lock`."""
    entry = ImportEntry(action_id, os.getpid(), get_process_start_time(os.getpid()), False, kind=kind, result={})
    _write(home, [*read_record(home), entry])


def update_entry(home: Path, action_id: str, **change: Any) -> None:
    """Apply *change* to the entry *action_id* names."""
    with record_lock(home):
        entries = list(read_record(home))
        for index in range(len(entries) - 1, -1, -1):
            if entries[index].action_id == action_id:
                entries[index] = replace(entries[index], **change)
                _write(home, entries)
                return


def register_child(home: Path, action_id: str, pid: int, keep_host: bool) -> None:
    """Publish the child before releasing the dashboard's admission lock."""
    entry = ImportEntry(action_id, pid, get_process_start_time(pid), keep_host)
    _write(home, [*read_record(home), entry])


def _begin(home: Path, keep_host: bool) -> bool:
    action_id = os.environ.get("HERMES_ACTION_ID")
    pid = os.getpid()
    try:
        with record_lock(home):
            if action_id:
                # A crash before publication releases the lock but must not authorize the
                # orphan, even if a replacement dashboard already retried the same key.
                entry = find(home, action_id)
                return entry is not None and entry.pid == pid and entry.live()
            # A direct CLI import takes the same one-at-a-time reservation the dashboard's do: never
            # while another import, or a copy of agents the dashboard runs itself, is still running.
            busy = running(home)
            if busy is not None:
                print("Another import is still running on this agent; nothing was restored.", file=sys.stderr)
                return False
            entry = ImportEntry(None, pid, get_process_start_time(pid), keep_host)
            _write(home, [*read_record(home), entry])
    except TimeoutError:
        # The record is busy (a dashboard import holds its lock): never proceed beside it.
        print("This agent's import record is busy (another import is starting); nothing was restored.",
              file=sys.stderr)
        return False
    except OSError as exc:
        _warn(exc)
        # Only a record store that is missing or cannot be locked here at all lets a direct CLI
        # import go ahead without a record; any other failure refuses, as contention does.
        return not action_id and _store_unavailable(exc)
    return True


def _store_unavailable(exc: OSError) -> bool:
    import errno
    return exc.errno in {errno.ENOENT, errno.ENOTDIR, errno.EROFS, errno.ENOSYS, errno.ENOLCK,
                         getattr(errno, "EOPNOTSUPP", errno.ENOTSUP), errno.ENOTSUP}


def _update_own(change: dict[str, Any]) -> None:
    """Apply *change* to this process's unfinished entry in the current home's record."""
    home = get_hermes_home()
    with record_lock(home):
        entries = list(read_record(home))
        for index in range(len(entries) - 1, -1, -1):
            if entries[index].pid == os.getpid() and not entries[index].finished:
                entries[index] = replace(entries[index], **change)
                _write(home, entries)
                return


def _warn(exc: OSError) -> None:
    print(f"  Could not update this agent's import record ({record_path(get_hermes_home())}): {exc}",
          file=sys.stderr)


def record_plain_restore_start() -> None:
    """After maintenance admission, even a failed restore may have replaced files."""
    if record_path(get_hermes_home()).is_file():
        _update_own({"plain_restore_started": True})


def record_undo_point(archive: Path, source: Path) -> None:
    """Called by the ``--keep-host`` import once it has its undo point."""
    try:
        _update_own({"undo_archive": str(archive), "source": str(source)})
    except OSError as exc:
        _warn(exc)


def run_recorded_import(args) -> Optional[int]:
    """``hermes import`` (``backup.run_import``), with its start and end in the home's record."""
    from hermes_cli.backup import run_import  # backup imports this module (through backup_keep_host)
    home = get_hermes_home()
    if not _begin(home, bool(getattr(args, "keep_host", False))):
        if os.environ.get("HERMES_ACTION_ID"):
            print("Import not registered by the dashboard; nothing was restored.", file=sys.stderr)
        return 1
    code = 1
    try:
        result = run_import(args)
        code = int(result or 0)
        return result
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
        raise
    finally:
        try:
            _update_own({"exit_code": code})
        except OSError as exc:
            _warn(exc)
