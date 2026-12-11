"""Lock-owning public entry points. The journal, never state.json, is authoritative."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from hermes_upgrade.engine.api import Evidence, Migration, Owed, Reporter
from hermes_upgrade.engine.home import Installation, readonly_views
from hermes_upgrade.engine.journal import InstallationJournal, Journal
from hermes_upgrade.engine.lock import installation_lock
from hermes_upgrade.engine.recovery import History, maintain, recover_locked, rollback_locked
from hermes_upgrade.engine.txn import execute, notice_entries
from hermes_upgrade.lib.fsx import create_private_file, fsync_file, replace


@dataclass(frozen=True, slots=True)
class RunResult:
    completed: int
    total: int
    owed: tuple[Owed, ...]
    recovery: RecoveryOutcome | None = None


@dataclass(frozen=True, slots=True)
class RecoveryOutcome:
    source: str
    target: str
    outcome: Literal['rolled-back', 'completed']
    owed: tuple[Owed, ...] | None  # None: legacy intent, historic obligations unknown.


@dataclass(frozen=True, slots=True)
class Status:
    pending: str | None
    committed: tuple[tuple[str, str], ...]
    baseline_size: int


def _status(journal: Journal) -> Status:
    """Derive status from the validated log and retained pre-images, never the summary cache."""
    h = History(journal)
    n = 0
    for op in h.baseline_ops():
        p = Path(op['backup'])
        if p.is_symlink() or p.is_file():
            n += p.lstat().st_size
        elif p.is_dir():
            n += sum(f.lstat().st_size for f in p.rglob('*') if not f.is_dir())
    return Status(h.undo[0] if h.undo else h.pending,
                  tuple((h.begin[t]['source'], h.begin[t]['target']) for t in h.active), n)


def _summary(journal: Journal) -> None:
    """Atomically rebuild state.json when the journal has advanced."""
    work = journal.path.parent
    payload = json.dumps(dict(seq=len(journal.records), **asdict(_status(journal))), sort_keys=True) + '\n'
    p = work / 'state.json'
    if not p.exists() or p.read_bytes() != payload.encode():
        tmp = work / 'state.new'
        tmp.unlink(missing_ok=True)
        create_private_file(tmp)
        tmp.write_bytes(payload.encode())
        fsync_file(tmp)
        replace(tmp, p)


def _recover(installation: Installation, journal: Journal, rollback: bool,
             reporter: Reporter | None) -> RecoveryOutcome | None:
    """Repair the tree before refreshing derived state and notifying observers."""
    result = recover_locked(installation, journal, rollback)
    _summary(journal)
    if result:
        if reporter:
            reporter.recovered(*result[:3])
        return RecoveryOutcome(*result)
    return None


def _validate_notices(migrations: Sequence[Migration]) -> None:
    for migration in migrations:
        for notice in migration.notices:
            if (notice.applies is None) == (notice.entries is None):
                raise ValueError(f'notice {notice.id}: expected exactly one of applies or entries')


def evaluate_notices(installation: Installation, migrations: Sequence[Migration], *,
                     evidence: Evidence) -> tuple[Owed, ...]:
    """Evaluate selected migrations' notices on the current, already recovered installation.

    Return unique Owed entries in migration/notice/home order. Never run steps, recover,
    journal or create a lock. Existing locks are respected. Hot stores may require a
    temporary private probe; remove only newly created empty probe parents on exit.
    """
    _validate_notices(migrations)
    with installation_lock(installation.root, create=False):
        work = installation.root / '.upgrade'
        absent = [p for p in (work / 'probe', work) if not p.exists(follow_symlinks=False)]
        try:
            with readonly_views(installation) as views:
                return tuple(dict.fromkeys(
                    entry for m in migrations
                    for entry in notice_entries(m, views, evidence, lambda d, t: None)
                ))
        finally:
            for path in absent:
                if path.is_dir() and not any(path.iterdir()):
                    path.rmdir()


def run(installation: Installation, migrations: Sequence[Migration], *, reporter: Reporter,
        evidence: Evidence) -> RunResult:
    """Commit each migration independently. A step or verification failure rolls back that migration,
    calls reporter.migration_failed, then propagates the exception. Earlier commits remain in place.
    An I/O failure past COMMIT_INTENT is instead resolved by journal recovery.
    """
    _validate_notices(migrations)
    total = len(migrations)
    owed = []
    with installation_lock(installation.root):
        j = InstallationJournal(installation.root)
        recovered = _recover(installation, j, False, reporter)
        if recovered and recovered.owed:
            owed.extend(recovered.owed)
        reporter.run_started(total, migrations[0].source if total else '',
                             migrations[-1].target if total else '')
        completed = 0
        try:
            for i, migration in enumerate(migrations, 1):
                units = [(s, n) for s in migration.steps for n in
                         (range(len(installation.homes)) if s.scope == 'each-home' else (0,))]
                reporter.migration_started(i, total, migration.source, migration.target, len(units))
                try:
                    owed.extend(execute(installation, migration, units, reporter, evidence, j, History(j)))
                except Exception as exc:
                    reporter.migration_failed(i, total, str(exc))
                    raise
                maintain(installation, j)
                _summary(j)
                completed += 1
                reporter.migration_committed(i, total)
        finally:
            owed = list(dict.fromkeys(owed))
            reporter.run_finished(completed, total, tuple(owed))
    return RunResult(completed, total, tuple(owed), recovered)


def recover(installation: Installation, *, rollback: bool = False,
            reporter: Reporter) -> RecoveryOutcome | None:
    """Return durable obligations; for a known completed intent, also emit run_finished(1, 1, owed)."""
    with installation_lock(installation.root):
        result = _recover(installation, InstallationJournal(installation.root), rollback, reporter)
        if result and result.outcome == 'completed' and result.owed is not None:
            reporter.run_finished(1, 1, result.owed)
        return result


def rollback(installation: Installation, *, force: bool = False, reporter: Reporter) -> None:
    """Return to the retained baseline; refuse later edits unless explicitly forced."""
    with installation_lock(installation.root):
        j = InstallationJournal(installation.root)
        _recover(installation, j, False, reporter)
        rollback_locked(j, force)
        maintain(installation, j)
        _summary(j)


def finalize(installation: Installation) -> None:
    """Durably release the baseline before deleting its remaining backups."""
    with installation_lock(installation.root):
        j = InstallationJournal(installation.root)
        _recover(installation, j, False, None)
        j.append('baseline', 'FINALIZED', {})
        maintain(installation, j)
        _summary(j)


def status(installation: Installation) -> Status:
    """Inspect the baseline and pending work without creating any installation state."""
    with installation_lock(installation.root, create=False):
        return _status(InstallationJournal(installation.root))
