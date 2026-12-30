"""The phase engine of ``hermes sessions migrate-store`` and of its rollbacks.

``migrate`` runs P0 to P8 under one maintenance reservation of the profile. Every phase records its completion in
``MIGRATION.json`` before the next starts, so a rerun of the same command resumes from the last durable marker; the
run clock ``started_at`` is recorded once and used for every ``now`` the migrator writes, so a resumed run writes the
same bytes as an uninterrupted one. The engine imports no application package: the caller passes in the config writer
(``write_provider``) and the reservation (``reserve(home)``, a context manager raising ``MigrationRefused('held')``
when another process holds the profile), the command's ``gateway.runtime_ownership.exclusive_maintenance``.

``point(name)`` is called at every phase boundary and switch step; it does nothing in the product and is the seam the
kill tests patch (with ``_runner.step_hook`` for the steps of P3).
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, ContextManager, Optional

from .. import _ddl
from . import _backup, _ledger, _preflight, _stage, _switch
from ._layout import V2_FILES, Layout
from .errors import MigrationFailed, MigrationRefused

__all__ = ["migrate", "point", "rollback_restore", "rollback_reverse", "status"]

Progress = Callable[[dict[str, Any]], None]
Reserve = Callable[[Path], ContextManager[Any]]
PHASES = ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8")


def point(name: str) -> None:
    """Called at each phase boundary and switch step; the product does nothing here."""


def _clock() -> float:
    return time.time()


def _no_progress(_info: dict[str, Any]) -> None:
    return None


def _default_provider_of(home: Path) -> str:
    from persistence_assembly import _provider_for_home

    return _provider_for_home(home)


# ---------------------------------------------------------------- the run ledger


def _done(led: Optional[dict[str, Any]], phase: str) -> bool:
    return bool(led) and led.get("phases", {}).get(phase, {}).get("status") == "done"


def _mark(layout: Layout, led: dict[str, Any], phase: str, status: str = "done", **extra: Any) -> None:
    led.setdefault("phases", {})[phase] = {"status": status, "finished_at": _clock() if status == "done" else None,
                                           **extra}
    led["phase"] = phase if status == "done" else led.get("phase")
    _ledger.write(layout.migration_json, led)


def _free_dir(make: Callable[[float], Path], at: float) -> Path:
    """``make(at)``, or ``make(at + k)`` for the first free name (two runs within one second)."""
    k = 0
    while make(at + k).exists():
        k += 1
    return make(at + k)


def _move_aside(layout: Layout, *, siblings: bool) -> Path:
    """Move this run's staged work, markers and (when it got that far) its switched-in siblings to
    ``work.stale-<UTC>/``; the backup stays where it is. Returns the stale directory."""
    dest = _free_dir(layout.stale_dir, _clock())
    dest.mkdir(parents=True)
    for path in (layout.staged_dir, layout.work_db, Path(f"{layout.work_db}-journal"), layout.checks_json,
                 layout.switch_json, layout.migration_json, layout.legacy, layout.source_copy.parent):
        if path.exists():
            os.replace(path, dest / path.name)
    if siblings:
        for name in _switch.SIBLINGS:
            if layout.live(name).exists():
                os.replace(layout.live(name), dest / name)
    _ledger.fsync_directory(layout.work)
    return dest


def _stale_rule(layout: Layout, led: Optional[dict[str, Any]], progress: Progress) -> Optional[dict[str, Any]]:
    """The run is stale when the live store changed after its backup: move it aside and start over at P1."""
    if not led or not _done(led, "P1") or _preflight.identity(layout.state_db) == led.get("source"):
        return led
    sw = _ledger.read(layout.switch_json) or {}
    dest = _move_aside(layout, siblings=sw.get("state") == "linked")
    progress({"phase": "stale", "moved_to": str(dest), "kept_backup": (led.get("backup") or {}).get("dir")})
    return None


def _new_ledger(layout: Layout, previous: list[Optional[str]]) -> dict[str, Any]:
    return {"run_id": uuid.uuid4().hex, "started_at": _clock(), "source": None, "backup": None, "phase": "P0",
            "phases": {}, "previous_backups": previous}


def _backup_dir(layout: Layout, led: dict[str, Any]) -> Path:
    return layout.home / led["backup"]["dir"]


# ---------------------------------------------------------------- P5 and P6


def _finalize(layout: Layout) -> dict[str, str]:
    """P5: foreign keys, optimize and a truncating checkpoint per staged file, fsync, then the fingerprint."""
    for name in V2_FILES:
        path = layout.staged(name)
        point(f"P5:fk:{name}")
        with closing(_switch.open_writer(path)) as conn:
            bad = conn.execute("PRAGMA foreign_key_check").fetchmany(5)
            if bad:
                raise MigrationFailed(f"{path} fails its foreign key check: {[tuple(r) for r in bad]}")
            conn.execute("PRAGMA optimize")
            point(f"P5:optimized:{name}")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        point(f"P5:checkpointed:{name}")
        _ledger.fsync_file(path)
    _ledger.fsync_directory(layout.staged_dir)
    point("P5:fingerprint")
    return _switch.fingerprint({name: layout.staged(name) for name in V2_FILES})


def _run_checks(backup: Path, staged: Path, legacy: Path, scratch: Path) -> dict[str, Any]:
    """P6. A build without the checks never passes them."""
    try:
        from ._checks import run_checks
    except ImportError as exc:
        return {"all_pass": False, "checks": [{"name": "available", "pass": False, "counts": {},
                                                "examples": [f"the post-migration checks are missing: {exc}"]}]}
    return run_checks(backup, staged, legacy=legacy, scratch=scratch)


def _discard_staged(layout: Layout, led: dict[str, Any]) -> None:
    """The staged files changed after P5: move them aside and forget P2 to P6 (the backup, P1, stays valid)."""
    dest = _free_dir(layout.stale_dir, _clock())
    dest.mkdir(parents=True)
    for path in (layout.staged_dir, layout.work_db, Path(f"{layout.work_db}-journal"), layout.checks_json):
        if path.exists():
            os.replace(path, dest / path.name)
    for phase in ("P2", "P3", "P4", "P5", "P6"):
        led.get("phases", {}).pop(phase, None)
    _ledger.write(layout.migration_json, led)


def _staged_elsewhere(layout: Layout, led: dict[str, Any], progress: Progress) -> bool:
    """Whether a run resumed before its switch moved a file holds staged files this Hermes cannot open (another
    sqlite-v2 schema version, or no sqlite-v2 stamp), or lost some after P2 (a discard cut short): they are this
    command's own unfinished output, the legacy store is unchanged (``_stale_rule`` ran first) and the backup stays,
    so they are moved aside and staged again. Read whether or not P2 is marked done, as ``create_files`` trusts its
    ``init`` step before P2 is marked."""
    if (_ledger.read(layout.switch_json) or {}).get("state") not in (None, "planned"):
        return False
    staged = {name: layout.staged(name) for name in V2_FILES}
    if _done(led, "P2") and not all(path.exists() for path in staged.values()):
        progress({"phase": "P2", "label": "Restaging: a staged file is missing"})
        return True
    try:
        _preflight.v2_files_current(staged)
    except MigrationRefused as refused:
        progress({"phase": "P2", "label": f"Restaging: {refused.detail.split(';')[0]}"})
        return True
    return False


# ---------------------------------------------------------------- migrate


def _plan_text(layout: Layout, size: int) -> str:
    return (f"Migrate {layout.state_db} ({size / 2**20:,.1f} MB) to the sqlite-v2 provider.\n"
            f"  A verified backup is written to {layout.home}/state.db.pre-v2-<UTC>/ and kept.\n"
            f"  The work area is {layout.work}; the store switches only after every check passes.\n"
            "  Stop every Hermes process using this profile first (gateway, Desktop, cron).")


def migrate(home: Path | str, *, confirm: Callable[[str], bool] = lambda _t: True, progress: Progress = _no_progress,
            write_provider: Callable[[str], None], reserve: Reserve, chunk: int = 20_000,
            provider_of: Optional[Callable[[Path], str]] = None) -> dict[str, Any]:
    """Migrate ``home``'s legacy store to the sqlite-v2 store, or resume a run; returns the report.

    Raises ``MigrationRefused`` (nothing switched) or ``MigrationFailed`` (resumable)."""
    layout = Layout(Path(home))
    provider_of = provider_of or _default_provider_of
    led = _ledger.read(layout.migration_json)
    previous: list[Optional[str]] = []
    if _preflight.is_v2(layout.state_db):
        # Before the provider or the ledger is read: a sqlite-v2 store at another version is told so, whichever way
        # it was made, and a done ledger is not moved aside for it.
        _preflight.v2_files_current({name: layout.live(name) for name in V2_FILES})
    finished = False
    if led and led.get("phase") == "done":
        if provider_of(layout.home) == "sqlite-v2" and _preflight.is_v2(layout.state_db):
            return {"status": "already_migrated", "backup": (led.get("backup") or {}).get("dir")}
        # Its ledger names the backup a --rollback restore needs: moved aside only once every refusal below has passed.
        previous = [(led.get("backup") or {}).get("dir")]
        finished, led = True, None
    # A finished run's SWITCH.json is moved aside with its work area below, never parsed.
    sw = (_ledger.read(layout.switch_json) or {}) if led else {}
    if led and sw.get("state") not in (None, "planned"):
        # A switch that moved a file under another Hermes: never finish it with files this Hermes cannot open. Before
        # that (no switch, or ``planned``) the staged files are this command's own and are restaged instead.
        _preflight.v2_files_current(_switch.locations(layout, sw["state"]))
    if led and (sw.get("state") in ("replaced", "configured") or _switch.renamed(layout, sw)):
        return _resume_switched(layout, led, progress=progress, write_provider=write_provider, reserve=reserve)
    _preflight.check_provider(layout.home, provider_of, "sqlite")
    _preflight.legacy_store(layout.state_db)
    _preflight.wal_usable(layout.home)
    if families := _stage.unsupported(layout.state_db):
        raise MigrationRefused("unsupported", (
            f"{layout.state_db} holds data this migrator does not carry yet: {', '.join(families)}"))
    _stage.refuse_invalid_payloads(layout.state_db)
    size = layout.state_db.stat().st_size
    copied = (_preflight.outdated(layout.state_db) is not None
              or _preflight.drift(layout.state_db) is not None
              or _preflight.backfill_unfinished(layout.state_db)
              or _preflight.parent_gone(layout.state_db))
    if not _done(led, "P1"):  # a resumed run already holds its backup and most of its files
        _preflight.check_disk(layout.home, size, _preflight.HEADROOM + (_preflight.COPY_HEADROOM if copied else 0))
    if not confirm(_plan_text(layout, size)):
        return {"status": "cancelled"}
    with reserve(layout.home):
        point("P0:reserved")
        _preflight.check_holders([layout.state_db])
        point("P0:holders")
        _preflight.require_quiet_wal(layout.state_db)
        point("P0:quiet")
        layout.rollback_json.unlink(missing_ok=True)  # the home holds a legacy store again: any rollback is over
        if finished:
            _move_aside(layout, siblings=False)
        if led is not None:
            fresh = _stale_rule(layout, led, progress)
            if fresh is None:
                previous = [d for d in (*led.get("previous_backups", []), (led.get("backup") or {}).get("dir")) if d]
            led = fresh
        if led is not None and _staged_elsewhere(layout, led, progress):
            _discard_staged(layout, led)
        if led is None:
            led = _new_ledger(layout, previous)
        return _phases(layout, led, progress=progress, write_provider=write_provider, chunk=chunk)


def _normalised_copy(layout: Layout, backup: Path) -> Optional[str]:
    """When ``backup`` is older than this Hermes's schema, lacks a declared table or column, main's message-uid
    backfill has not finished on it, or a session names a parent that is gone, copy it to ``Layout.source_copy`` and
    bring it up to date there (``_preflight.normalise``; the live store and the backup are never opened writable).
    Returns what it repaired."""
    reason = _preflight.outdated(backup, immutable=True)
    if reason is None:
        reason = _preflight.drift(backup, immutable=True)
    if reason is None and _preflight.backfill_unfinished(backup, immutable=True):
        reason = "message_uid backfill unfinished"
    if reason is None and _preflight.parent_gone(backup, immutable=True):
        reason = "a session's parent is gone"
    if layout.source_copy.parent.exists():
        shutil.rmtree(layout.source_copy.parent)
    if reason is None:
        return None
    layout.source_copy.parent.mkdir(mode=0o700, parents=True)
    shutil.copyfile(backup, layout.source_copy)
    _preflight.normalise(layout.source_copy.parent)
    _switch.checkpoint_truncate(layout.source_copy)
    point("P1:normalised")
    return reason


def _source(layout: Layout, led: dict[str, Any]) -> Path:
    """What P2 to P6 read as the legacy store: the backup, or its normalised copy."""
    return layout.source_copy if led.get("normalised") else _backup_dir(layout, led) / "state.db"


def _phases(layout: Layout, led: dict[str, Any], *, progress: Progress, write_provider: Callable[[str], None],
            chunk: int) -> dict[str, Any]:
    now = float(led["started_at"])
    if not _done(led, "P1") or not (_backup_dir(layout, led) / "state.db").exists() or not _source(layout, led).exists():
        progress({"phase": "P1", "label": "Backing up the store"})
        led["source"] = _preflight.identity(layout.state_db)
        if not led.get("backup"):
            led["backup"] = {"dir": _free_dir(layout.backup_dir, now).name}
        _mark(layout, led, "P1", "running")
        manifest = _backup.take(layout.state_db, _backup_dir(layout, led), led["source"])
        led["backup"]["sha256"] = manifest["sha256"]
        led["backup"]["byte_identical"] = manifest["sha256"] == manifest["live_sha256"]
        led["normalised"] = _normalised_copy(layout, _backup_dir(layout, led) / "state.db")
        _mark(layout, led, "P1")
        point("P1:done")
    backup = _backup_dir(layout, led) / "state.db"
    source = _source(layout, led)
    if not _done(led, "P2"):
        point("P2:entry")
        progress({"phase": "P2", "label": "Creating the sqlite-v2 files"})
        _stage.create_files(layout, source, now=now)
        _mark(layout, led, "P2")
        point("P2:done")
    if not _done(led, "P3"):
        point("P3:entry")
        names = _stage.step_names()
        progress({"phase": "P3", "label": "Migrating", "total": len(names), "index": 0})
        records = _stage.migrate(layout, source, now=now, chunk=chunk, progress=lambda r: progress(
            {"phase": "P3", "label": "Migrating", "step": r.get("step"), "total": len(names),
             "index": names.index(r["step"]) + 1 if r.get("step") in names else 0}))
        _mark(layout, led, "P3", steps=[r.get("step") for r in records])
        point("P3:done")
    if not _done(led, "P4"):
        point("P4:entry")
        progress({"phase": "P4", "label": "Building the projections"})
        cursor = _stage.project(layout, now=now)
        _mark(layout, led, "P4", cursor=cursor)
        point("P4:done")
    if not _done(led, "P5"):
        progress({"phase": "P5", "label": "Finalizing the sqlite-v2 files"})
        _mark(layout, led, "P5", staged_fingerprint=_finalize(layout))
        point("P5:done")
    fingerprint = led["phases"]["P5"]["staged_fingerprint"]
    switching = (_ledger.read(layout.switch_json) or {}).get("state") not in (None, "planned")
    checks = _ledger.read(layout.checks_json) if switching else None
    if not switching:  # P6 reruns whole on every resume until the switch has moved a file
        point("P6:entry")
        progress({"phase": "P6", "label": "Checking the migrated store"})
        if _switch.fingerprint({name: layout.staged(name) for name in V2_FILES}) != fingerprint:
            progress({"phase": "P6", "label": "The staged files changed after they were finalized; rebuilding"})
            _discard_staged(layout, led)
            return _phases(layout, led, progress=progress, write_provider=write_provider, chunk=chunk)
        result = _run_checks(backup, layout.staged_dir, source, layout.work)
        checks = {"all_pass": bool(result.get("all_pass")), "checks": result.get("checks", []),
                  "staged_fingerprint": fingerprint}
        _ledger.write(layout.checks_json, checks)
        point("P6:written")
        _mark(layout, led, "P6", all_pass=checks["all_pass"])
        if not checks["all_pass"]:
            failed = [c.get("name") for c in checks["checks"] if not c.get("pass")]
            raise MigrationRefused("checks_failed", (
                f"the post-migration checks failed ({', '.join(map(str, failed))}); see {layout.checks_json}. "
                "Nothing was switched; your store is unchanged"))
        point("P6:done")
    return _switch_and_report(layout, led, checks, progress=progress, write_provider=write_provider)


def _switch_and_report(layout: Layout, led: dict[str, Any], checks: Optional[dict[str, Any]], *, progress: Progress,
                       write_provider: Callable[[str], None]) -> dict[str, Any]:
    if not _done(led, "P7"):
        progress({"phase": "P7", "label": "Switching"})
        _switch.forward(layout, checks=checks, source=led["source"], identity_of=_preflight.identity,
                        write_provider=write_provider)
        _mark(layout, led, "P7")
        point("P7:done")
    return _report(layout, led, progress)


def _resume_switched(layout: Layout, led: dict[str, Any], *, progress: Progress,
                     write_provider: Callable[[str], None], reserve: Reserve) -> dict[str, Any]:
    """A rerun after the replace: the home holds the sqlite-v2 store; roll the config and the report forward. The
    provider is not checked: it is ``sqlite`` (replaced) or ``sqlite-v2`` (configured), either this run's own."""
    with reserve(layout.home):
        _preflight.check_v2_holders(layout.state_db)
        return _switch_and_report(layout, led, _ledger.read(layout.checks_json), progress=progress,
                                  write_provider=write_provider)


def _report(layout: Layout, led: dict[str, Any], progress: Progress) -> dict[str, Any]:
    """P8: release the legacy link when the backup is byte-identical to it, delete the staged work, keep the ledgers
    and the backup."""
    point("P8:entry")
    progress({"phase": "P8", "label": "Cleaning up"})
    backup_dir = _backup_dir(layout, led)
    kept_legacy = None
    link = layout.legacy_link
    if link.exists():
        if _ledger.sha256_file(link) == led["backup"]["sha256"]:
            link.unlink()
        else:
            kept_legacy = str(link)
    point("P8:released")
    for path in (layout.work_db, Path(f"{layout.work_db}-journal")):
        path.unlink(missing_ok=True)
    for directory in (layout.staged_dir, layout.source_copy.parent):
        if directory.exists():
            shutil.rmtree(directory)
    if layout.legacy.exists() and not any(layout.legacy.iterdir()):
        layout.legacy.rmdir()
    led["kept_legacy"] = kept_legacy
    _mark(layout, led, "P8")
    led["phase"] = "done"
    _ledger.write(layout.migration_json, led)
    return {"status": "migrated", "run_id": led["run_id"], "backup": str(backup_dir),
            "backup_sha256": led["backup"]["sha256"], "kept_legacy": kept_legacy,
            "checks": str(layout.checks_json), "migration": str(layout.migration_json),
            "previous_backups": [str(layout.home / d) for d in led.get("previous_backups", []) if d]}


# ---------------------------------------------------------------- rollback


def _rollback_record(layout: Layout, mode: str) -> Optional[dict[str, Any]]:
    record = _ledger.read(layout.rollback_json)
    if record is None or record.get("state") == "done":
        return None
    if record.get("mode") != mode and record.get("state") in ("planned", "staged"):  # nothing was switched yet
        return None
    if record.get("mode") != mode:
        raise MigrationRefused("changed", (
            f"a rollback by {record.get('mode')} is in progress ({layout.rollback_json}); re-run that one"))
    return record


def _rollback_guards(layout: Layout, record: Optional[dict[str, Any]], provider_of: Callable[[Path], str],
                     staging: Path, *, reads_store: bool = False) -> None:
    """Refuse unless the home is a sqlite-v2 store under ``sqlite-v2`` (``reads_store``: at this Hermes's schema
    version, which the reverse needs to read it); skipped once the rollback has put its store in place (``replaced``
    or later, or ``linked`` with ``staging`` already renamed into the home). A restore only moves files, so it takes a
    store at any version."""
    if record and (record["state"] in ("replaced", "configured")
                   or (record["state"] == "linked" and not staging.exists())):
        return
    _preflight.check_provider(layout.home, provider_of, "sqlite-v2")
    _preflight.v2_store(layout.home)
    if reads_store:
        _preflight.v2_files_current({name: layout.live(name) for name in V2_FILES},
                                    also="; or use --rollback restore, which returns the store as it was at the "
                                         "migration: the sessions written since the migration are not in it")


def _finish_rollback(layout: Layout, record: dict[str, Any], ok: bool) -> dict[str, Any]:
    record = {**record, "state": "done", "pass": ok, "finished_at": _clock()}
    _ledger.write(layout.rollback_json, record)
    led = _ledger.read(layout.migration_json)
    if led is not None:
        led["phase"] = "done"
        led["rolled_back"] = {"mode": record["mode"], "at": record["at"]}
        _ledger.write(layout.migration_json, led)
    return record


def rollback_restore(home: Path | str, *, confirm: Callable[[str], bool] = lambda _t: True,
                     progress: Progress = _no_progress, write_provider: Callable[[str], None], reserve: Reserve,
                     backup: Optional[Path | str] = None,
                     provider_of: Optional[Callable[[Path], str]] = None) -> dict[str, Any]:
    """Put the backup's bytes back at ``home/state.db`` and select ``sqlite``; the sqlite-v2 files are kept in
    ``state.db.v2-retired-<UTC>/``. Pass rule: ``sha256(state.db) == MANIFEST.sha256``."""
    layout = Layout(Path(home))
    provider_of = provider_of or _default_provider_of
    record: Optional[dict[str, Any]] = _rollback_record(layout, "restore")
    _rollback_guards(layout, record, provider_of, layout.rollback_staging)
    if backup is not None:
        backup_dir = Path(backup)
    elif record is not None:
        backup_dir = layout.home / record["backup"]
    else:
        led = _ledger.read(layout.migration_json) or {}
        if not (led.get("backup") or {}).get("dir"):
            raise MigrationRefused("no_backup", f"no backup is recorded in {layout.migration_json}; pass --backup")
        backup_dir = layout.home / led["backup"]["dir"]
    manifest = _backup.verify(backup_dir)
    if record is None or record["state"] in ("planned", "staged"):  # the later writes are still in use: ask again
        held = _preflight.legacy_row_counts(backup_dir / "state.db")
        lost = _preflight.v2_row_counts(layout.state_db)
        text = (f"Restore {backup_dir / 'state.db'} over the sqlite-v2 store in {layout.home}.\n"
                f"  The backup holds {held['sessions']} sessions and {held['messages']} messages; the sqlite-v2 store "
                f"now holds {lost['sessions']} sessions and {lost['messages']} messages. "
                "Everything written since the migration is not in the backup;\n"
                "  the sqlite-v2 files are kept in state.db.v2-retired-<UTC>/.")
        if not confirm(text):
            return {"status": "cancelled"}
    staging = layout.rollback_staging
    with reserve(layout.home):
        _preflight.check_v2_holders(layout.state_db)
        _preflight.check_holders([staging])
        if record is None or record["state"] == "planned":
            if record is None:
                shutil.rmtree(layout.rollback_work, ignore_errors=True)  # of a reverse stopped before it switched
                at = _clock()
                record = {"mode": "restore", "state": "planned", "at": at,
                          "backup": os.path.relpath(backup_dir, layout.home), "manifest_sha256": manifest["sha256"],
                          "retired": _free_dir(layout.retired_dir, at).name}
                _ledger.write(layout.rollback_json, record)
            point("R:planned")
            progress({"phase": "R", "label": "Copying the backup"})
            if _backup.copy_bytes(backup_dir / "state.db", staging) != manifest["sha256"]:
                staging.unlink(missing_ok=True)
                raise MigrationRefused("backup_mismatch",
                                       f"the staged copy of {backup_dir} does not match its manifest")
            point("R:verified")
            record = {**record, "state": "staged"}
            _ledger.write(layout.rollback_json, record)
        elif record["state"] in ("staged", "linked") and staging.exists():
            if _ledger.sha256_file(staging) != manifest["sha256"]:
                _backup.copy_bytes(backup_dir / "state.db", staging)
        restored = manifest["sha256"]
        record = _switch.reverse(layout, layout.rollback_json, record, staging=staging,
                                 retired=layout.home / record["retired"], write_provider=write_provider,
                                 is_restored=lambda p: _ledger.sha256_file(p) == restored)
        ok = _ledger.sha256_file(layout.state_db) == restored
        record = _finish_rollback(layout, record, ok)
    if not ok:
        raise MigrationFailed(f"{layout.state_db} does not hash to the backup's manifest after the restore")
    return {"status": "restored", "backup": str(backup_dir), "sha256": restored,
            "retired": str(layout.home / record["retired"])}


def rollback_reverse(home: Path | str, *, confirm: Callable[[str], bool] = lambda _t: True,
                     progress: Progress = _no_progress, write_provider: Callable[[str], None], reserve: Reserve,
                     chunk: int = 20_000,
                     provider_of: Optional[Callable[[Path], str]] = None) -> dict[str, Any]:
    """Rebuild a legacy store from the sqlite-v2 store, check it, and switch back to ``sqlite``; the sqlite-v2 files are
    kept in ``state.db.v2-retired-<UTC>/``."""
    layout = Layout(Path(home))
    provider_of = provider_of or _default_provider_of
    record: Optional[dict[str, Any]] = _rollback_record(layout, "reverse")
    _rollback_guards(layout, record, provider_of, layout.rollback_work / "state.db", reads_store=True)
    if record is None or record["state"] == "planned":
        _refuse_uncarried(layout, None)
    if record is None and not confirm(
            f"Rebuild a legacy store from the sqlite-v2 store in {layout.home} and switch back to it.\n"
            "  Fields sqlite-v2 derives are recomputed (message ids, display order, derived counters);\n"
            "  the sqlite-v2 files are kept in state.db.v2-retired-<UTC>/."):
        return {"status": "cancelled"}
    target = layout.rollback_work / "state.db"
    with reserve(layout.home):
        _preflight.check_v2_holders(layout.state_db)
        if record is not None and _reverse_stale(layout, record, target):
            progress({"phase": "RV", "label": "The store changed after the rebuild started; rebuilding"})
            record = {**record, "state": "planned", "source": None, "staged_sha256": None}
            _ledger.write(layout.rollback_json, record)
        if record is None or record["state"] == "planned":
            _refuse_uncarried(layout, record)
            if record is None:
                layout.rollback_staging.unlink(missing_ok=True)  # of a restore stopped before it switched
                at = _clock()
                record = {"mode": "reverse", "state": "planned", "at": at,
                          "retired": _free_dir(layout.retired_dir, at).name}
            if not record.get("source"):
                if layout.rollback_work.exists():
                    shutil.rmtree(layout.rollback_work)
                for name in V2_FILES:
                    _switch.checkpoint_truncate(layout.live(name))
                record = {**record, "source": _v2_identity(layout)}
            _ledger.write(layout.rollback_json, record)
            try:
                from ._checks import run_reverse_checks
                from ._reverse import STEPS as reverse_steps, reverse_build
            except ImportError as exc:
                raise MigrationFailed(f"the reverse migration is not available in this build: {exc}") from exc
            layout.rollback_work.mkdir(parents=True, exist_ok=True)
            point("RV:entry")
            progress({"phase": "RV", "label": "Rebuilding the legacy store"})
            names = [step.name for step in reverse_steps]
            reverse_build(layout.home, target, now=float(record["at"]), chunk=chunk, progress=lambda r: progress(
                {"phase": "RV", "label": "Rebuilding the legacy store", "step": r.get("step"), "total": len(names),
                 "index": names.index(r["step"]) + 1 if r.get("step") in names else 0}))
            point("RV:built")
            progress({"phase": "RV", "label": "Checking the rebuilt store"})
            result = run_reverse_checks(layout.home, target, scratch=layout.rollback)
            _ledger.write(layout.rollback / "CHECKS.json", result)
            if not result.get("all_pass"):
                # Like ``_refuse_uncarried``: a refused run drops its own record and work, so ``--rollback restore``
                # stays open; CHECKS.json is kept.
                shutil.rmtree(layout.rollback_work)
                layout.rollback_json.unlink()
                raise MigrationRefused("checks_failed", (
                    f"the reverse checks failed; see {layout.rollback / 'CHECKS.json'}. Nothing was switched; "
                    "--rollback restore returns the pre-migration backup"))
            _switch.checkpoint_truncate(target)
            for suffix in _switch.SIDECARS:
                Path(f"{target}{suffix}").unlink(missing_ok=True)
            record = {**record, "state": "staged", "staged_sha256": _ledger.sha256_file(target)}
            _ledger.write(layout.rollback_json, record)
            point("RV:staged")
        if _reverse_stale(layout, record, target):
            raise MigrationRefused("changed", (
                f"{layout.state_db} was written while the legacy store was rebuilt; nothing was switched. Stop every "
                "Hermes process using this profile, then re-run to rebuild it with those writes"))
        staged = record["staged_sha256"]
        record = _switch.reverse(layout, layout.rollback_json, record, staging=target,
                                 retired=layout.home / record["retired"], write_provider=write_provider,
                                 is_restored=lambda p: _ledger.sha256_file(p) == staged)
        ok = _ledger.sha256_file(layout.state_db) == staged
        record = _finish_rollback(layout, record, ok)
    if not ok:
        raise MigrationFailed(f"{layout.state_db} does not hash to the checked rebuild after the switch")
    return {"status": "reversed", "retired": str(layout.home / record["retired"]), "pass": record["pass"]}


def _refuse_uncarried(layout: Layout, record: Optional[dict[str, Any]]) -> None:
    """Refuse a reverse (re)built from a store holding families it does not carry, or a prefix naming a body the store
    lacks (the forward's C0 body check: the reverse would bring that prefix's sessions back without it); a refused run
    drops its own rollback record and work, so ``--rollback restore`` stays open."""
    from ._check_sides import V2Side
    from ._reverse import missing_body, unsupported

    v2 = V2Side(layout.home)
    families = unsupported(v2)
    missing = None if families else missing_body(v2)
    if not families and missing is None:
        return
    if record is not None:
        if layout.rollback_work.exists():
            shutil.rmtree(layout.rollback_work)
        layout.rollback_json.unlink(missing_ok=True)
    if families:
        raise MigrationRefused("unsupported", (
            f"{layout.state_db} holds data the reverse migration does not carry: {', '.join(families)}; "
            "use --rollback restore, which returns the pre-migration backup"))
    assert missing is not None  # neither: returned above
    sessions = ", ".join(missing["sessions"]) or "none"
    others = missing["prefixes"] - 1
    raise MigrationRefused("unsupported", (
        f"{layout.state_db} cannot be rebuilt as a legacy store: the prefix {missing['prefix']} names the body "
        f"{missing['body']}, which {missing['table']} does not hold"
        + (f" ({others} other prefix(es) name a missing body too)" if others else "")
        + f"; sessions using that prefix: {sessions}. The reverse would bring those sessions back without that body. "
        "The store was not changed. No command of this Hermes recreates a body row: put the missing row back into "
        f"{missing['table']} from a copy of this store that still holds it (its key is the body hash above), then "
        "run the reverse. Without such a copy this Hermes cannot reconstruct that body"))


def _v2_identity(layout: Layout) -> dict[str, Any]:
    return {name: _preflight.identity(layout.live(name)) for name in V2_FILES}


def _reverse_stale(layout: Layout, record: dict[str, Any], target: Path) -> bool:
    """Whether a resumed reverse must rebuild: before its target takes the name, the live sqlite-v2 files changed
    since the rebuild started (a write between the runs), or the checked target no longer hashes to its record."""
    if record["state"] not in ("planned", "staged", "linked") or (record["state"] == "linked" and not target.exists()):
        return False
    if record.get("source") and _v2_identity(layout) != record["source"]:
        return True
    return record["state"] != "planned" and _ledger.sha256_file(target) != record.get("staged_sha256")


# ---------------------------------------------------------------- status


def _stamped_v2(state_db: Path, app_id: int) -> bool:
    """``_preflight.is_v2(state_db)`` for a SQLite file whose header ``app_id`` is already read: the header's stamp,
    else (a young store holds its stamp only in its WAL) SQLite's answer; the header is not read again."""
    stamp = _ddl.STAMPS["state.db"].application_id
    if app_id == stamp:
        return True
    try:
        with closing(_preflight.connect_ro(state_db)) as conn:
            return conn.execute("PRAGMA application_id").fetchone()[0] == stamp
    except sqlite3.DatabaseError:
        return False


def status(home: Path | str) -> dict[str, Any]:
    """What the ledgers say about the home's migration and rollback, read only."""
    layout = Layout(Path(home))
    checks = _ledger.read(layout.checks_json)
    app_id = _preflight.application_id(layout.state_db) if layout.state_db.exists() else None
    return {
        "home": str(layout.home),
        "store": None if app_id is None else ("sqlite-v2" if _stamped_v2(layout.state_db, app_id) else "legacy"),
        "migration": _ledger.read(layout.migration_json),
        "switch": _ledger.read(layout.switch_json),
        "checks": None if checks is None else {"all_pass": checks.get("all_pass"),
                                               "failed": [c.get("name") for c in checks.get("checks", [])
                                                          if not c.get("pass")]},
        "rollback": _ledger.read(layout.rollback_json),
        "backups": [str(p) for p in layout.backups()],
    }
