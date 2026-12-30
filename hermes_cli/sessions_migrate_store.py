"""``hermes sessions migrate-store``: move this profile's session store to the sqlite-v2 provider, or back.

A ``_PRE_DB_HANDLERS`` action: the command owns every open of the store (the dispatcher's eager writer open would
open it under the configured provider before the command could refuse). The engine is
``persistence.sqlite_v2.migrate``; this module supplies the confirmation, the progress line, the maintenance
reservation and the config writer, the only place that writes ``persistence.provider``. Every path returns an int: 0
done (or declined), 1 refused or failed (nothing switched unless the output says so), 130 interrupted (re-run to
resume).
"""

from __future__ import annotations

import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Iterator

_ROLLBACK_MODES = ("restore", "reverse")

# A run stopped between the replace of state.db and the write of the setting leaves a store the configured provider
# cannot open; the re-run finishes it.
_RESUME = ("re-run the same command to resume (see --status). If the run stopped in the middle of its switch, Hermes "
           "cannot open its sessions until then.")

_ROLLBACK_HELP = """Choose how to go back to the legacy store:
  hermes sessions migrate-store --rollback restore
      Put the verified backup taken before the migration back, byte for byte. Everything written since the
      migration (sessions, messages, usage) is not in the backup and is left only in the retired sqlite-v2 files.
  hermes sessions migrate-store --rollback reverse
      Rebuild a legacy store from the current sqlite-v2 store, keeping what was written since the migration.
      Fields sqlite-v2 derives are recomputed (message ids, display order, derived counters).
Both keep the sqlite-v2 files in state.db.v2-retired-<UTC>/ until you remove them."""


def add_migrate_store_parser(sessions_subparsers) -> None:
    parser = sessions_subparsers.add_parser(
        "migrate-store", help="Move this profile's session store to the sqlite-v2 provider (or roll back)",
        description="Back up the legacy session store, migrate it to the sqlite-v2 provider in a work area, "
            "check the result against the backup, and only then switch the store and persistence.provider. "
            "Stop the gateway, the Desktop app and cron for this profile first. Safe to interrupt: re-running "
            "the same command resumes. Use -p/--profile for another profile.")
    parser.add_argument("--rollback", nargs="?", const="", default=None, metavar="{restore,reverse}",
        help="Go back to the legacy store: 'restore' the pre-migration backup, or 'reverse' migrate the sqlite-v2 "
             "store; with no mode, explain both")
    parser.add_argument("--backup", default=None, metavar="DIR",
        help="With --rollback restore: the state.db.pre-v2-<UTC> directory to restore (default: this run's)")
    parser.add_argument("--yes", "-y", action="store_true", help="Skip the confirmation prompt")
    parser.add_argument("--resume", action="store_true",
        help="Resume an interrupted run (a re-run always resumes; accepted for clarity)")
    parser.add_argument("--status", action="store_true", help="Print the migration and rollback ledgers and exit")


def write_provider(name: str) -> None:
    """Select ``persistence.provider: <name>`` in this profile's config.yaml, keeping every other key, then fsync
    the config directory (the same read-then-atomic-write ``hermes config set`` uses)."""
    from hermes_cli.config import atomic_config_write, get_config_path, require_readable_config_before_write
    from utils.files import fsync_directory

    path = get_config_path()
    data = require_readable_config_before_write(path)
    section = data.get("persistence")
    if not isinstance(section, dict):
        section = {}
        data["persistence"] = section
    section["provider"] = name
    atomic_config_write(path, data)
    fsync_directory(path.parent)


def require_provider_writable(home: Path) -> None:
    """Refuse before any file moves when ``persistence.provider`` cannot be written, or would not take effect."""
    import os

    from hermes_cli.config import get_config_path, require_writable_config
    from hermes_cli.config_store import check_key_write_locks

    check_key_write_locks(home, sets=["persistence.provider"])
    path = get_config_path()
    require_writable_config(path)
    real = Path(os.path.realpath(path))
    if not os.access(real.parent, os.W_OK):
        raise PermissionError(f"{path} cannot be replaced: {real.parent} is not writable")
    if os.name == "nt" and real.exists() and not os.access(real, os.W_OK):  # Windows never replaces a read-only file
        raise PermissionError(f"{path} cannot be replaced: {real} is marked read-only")


@contextmanager
def reserve(home: Path) -> Iterator[None]:
    """The whole run holds the profile's maintenance reservation, which also keeps a gateway from starting; another
    holder is the engine's ``held`` refusal."""
    from gateway.runtime_ownership import OwnershipConflict, exclusive_maintenance
    from persistence.sqlite_v2.migrate import MigrationRefused

    stack = ExitStack()
    try:
        stack.enter_context(exclusive_maintenance([home], purpose="migrate-store"))
    except OwnershipConflict as exc:
        raise MigrationRefused("held", str(exc)) from exc
    with stack:
        yield


class _MigrateProgress:
    """One self-overwriting line per phase, space-padded over the previous text (``_OptimizeProgress`` pattern)."""

    def __init__(self) -> None:
        self._phase: Any = None
        self._line = ""

    def __call__(self, info: dict[str, Any]) -> None:
        phase = info.get("phase")
        if phase == "stale":
            self.close()
            print(f"  The store changed after the last attempt's backup; its work moved to {info.get('moved_to')}. "
                  "Starting over from a new backup (the old backup is kept).")
            return
        if phase != self._phase:
            self.close()
            self._phase = phase
        line = f"  {info.get('label', phase)}"
        if info.get("step"):
            line += f": {info['step']} ({info.get('index', 0)}/{info.get('total', 0)})"
        self._draw(line)

    def _draw(self, line: str) -> None:
        if line == self._line:
            return
        print(f"\r{line}{' ' * max(0, len(self._line) - len(line))}", end="", flush=True)
        self._line = line

    def close(self) -> None:
        if self._line:
            print(flush=True)
        self._line = ""


def _confirmer(args):
    """The engine's ``confirm(text) -> bool``; the exit code of a declined or unanswerable prompt is kept."""
    outcome: dict[str, int | None] = {"code": None}

    def confirm(text: str) -> bool:
        print(text)
        if getattr(args, "yes", False):
            return True
        from hermes_cli.sessions_cmd import _confirm_or_exit_code

        outcome["code"] = _confirm_or_exit_code("Proceed? [y/N] ")
        return outcome["code"] is None

    return confirm, outcome


def _print_report(report: dict[str, Any]) -> None:
    status = report.get("status")
    if status == "already_migrated":
        print("This profile's store is already on the sqlite-v2 provider; nothing to do.")
        return
    if status == "migrated":
        print("✓ Migrated to the sqlite-v2 provider; persistence.provider is now sqlite-v2.")
        print(f"  Backup (kept until you remove it): {report['backup']}\n  sha256 {report['backup_sha256']}")
        if report.get("kept_legacy"):
            print(f"  The backup is not byte-identical to the original file, so both are kept: {report['kept_legacy']}")
        for old in report.get("previous_backups", []):
            print(f"  An earlier attempt's backup is also kept: {old}")
        print(f"  Checks: {report['checks']}\n  Go back with: hermes sessions migrate-store --rollback restore "
              "(or --rollback reverse to keep what you write from now on)")
    elif status == "restored":
        print(f"✓ Restored the pre-migration backup; persistence.provider is now sqlite.\n"
              f"  The sqlite-v2 files are kept in {report['retired']}")
    elif status == "reversed":
        print(f"✓ Rebuilt the legacy store from the sqlite-v2 store; persistence.provider is now sqlite.\n"
              f"  The sqlite-v2 files are kept in {report['retired']}")


def cmd_migrate_store(args) -> int:
    from hermes_constants import get_hermes_home
    from persistence.sqlite_v2 import migrate as engine

    home = Path(get_hermes_home())
    if getattr(args, "status", False):
        print(json.dumps(engine.status(home), indent=2, default=str))
        return 0
    rollback = getattr(args, "rollback", None)
    if rollback == "":
        print(_ROLLBACK_HELP)
        return 1
    if rollback is not None and rollback not in _ROLLBACK_MODES:
        print(f"Unknown rollback mode {rollback!r}.\n{_ROLLBACK_HELP}")
        return 1
    confirm, outcome = _confirmer(args)
    progress = _MigrateProgress()
    try:
        require_provider_writable(home)
        if rollback == "restore":
            report = engine.rollback_restore(home, confirm=confirm, progress=progress, write_provider=write_provider,
                                             reserve=reserve, backup=getattr(args, "backup", None))
        elif rollback == "reverse":
            report = engine.rollback_reverse(home, confirm=confirm, progress=progress, write_provider=write_provider,
                                             reserve=reserve)
        else:
            report = engine.migrate(home, confirm=confirm, progress=progress, write_provider=write_provider,
                                    reserve=reserve)
    except KeyboardInterrupt:
        progress.close()
        print(f"\nInterrupted. Nothing is lost; {_RESUME}")
        return 130
    except engine.MigrationRefused as exc:
        progress.close()
        print(f"Refusing `hermes sessions migrate-store` ({exc.reason}):\n{exc.detail}")
        return 1
    except engine.MigrationFailed as exc:
        progress.close()
        print(f"migrate-store failed: {exc}\nTo go on, {_RESUME}")
        return 1
    except Exception as exc:  # health: allow BLE001 -- every failure is reported and exits 1, never a traceback
        progress.close()
        print(f"migrate-store failed: {type(exc).__name__}: {exc}\nTo go on, {_RESUME}")
        return 1
    progress.close()
    if report.get("status") == "cancelled":
        return outcome["code"] or 0
    _print_report(report)
    return 0
