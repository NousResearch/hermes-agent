"""Lock-owning invocation and single-command wrappers. Only the journal is authoritative."""

import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from hermes_upgrade.engine.api import (
    Evidence,
    Migration,
    Owed,
    ReadOnlyViewError,
    Reporter,
    Step,
    UpgradeError,
)
from hermes_upgrade.engine.external import ExternalLocation, declarations
from hermes_upgrade.engine.home import Installation, readonly_views
from hermes_upgrade.engine.journal import InstallationJournal, Journal
from hermes_upgrade.engine.lock import installation_lock
from hermes_upgrade.engine.recovery import History, journal_seals, maintain, recover_locked, rollback_locked
from hermes_upgrade.engine.txn import Context, check_holds, decision, execute, notice_entries
from hermes_upgrade.lib.fsx import create_private_file, fsync_file, replace


class MigrationRolledBackError(UpgradeError):
    """The failing migration was durably abandoned. Earlier migrations remain committed."""

    def __init__(self, migration: str, cause: Exception):
        self.migration = migration
        self.cause = cause
        super().__init__(f'{migration} rolled back: {str(cause) or type(cause).__name__}')


class RecoveryRequiredError(UpgradeError):
    """An interrupted transaction or undo needs recovery before further work."""


class NoBaselineError(UpgradeError):
    """There is no retained migration to undo."""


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
    owed: tuple[Owed, ...] | None
    skipped_externals: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Status:
    pending: str | None
    committed: tuple[tuple[str, str], ...]
    baseline_size: int
    backup_locations: tuple[Path, ...] = ()
    external_files: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class UnitPlan:
    step: str
    home: str
    reason: Literal['needed', 'not-needed', 'level', 'held']

    @property
    def needed(self) -> bool:
        return self.reason == 'needed'


@dataclass(frozen=True, slots=True)
class MigrationPlan:
    source: str
    target: str
    units: tuple[UnitPlan, ...]
    held: frozenset[str]
    externals: tuple[ExternalLocation, ...] = ()


def _status(journal: Journal) -> Status:
    h = History(journal)
    size = 0
    backups = []
    for op in h.baseline_ops():
        p = Path(op['backup'])
        if p.is_symlink() or p.is_file():
            size += p.lstat().st_size
        elif p.is_dir():
            size += sum(f.lstat().st_size for f in p.rglob('*') if not f.is_dir())
        else:
            continue
        backups.append(p)
    return Status(h.undo[0] if h.undo else h.rollback_check[0] if h.rollback_check else h.pending,
                  tuple((h.begin[t]['source'], h.begin[t]['target']) for t in h.active), size, tuple(backups),
                  tuple(sorted({op['path'] for op in h.baseline_ops() if op['kind'] == 'EXTERNAL'})))


def _summary(journal: Journal) -> None:
    """Keep absolute backup paths out of portable state; status derives them on demand."""
    work = journal.path.parent
    state = asdict(_status(journal))
    del state['backup_locations'], state['external_files']
    payload = json.dumps(dict(seq=len(journal.records), **state), sort_keys=True) + '\n'
    p = work / 'state.json'
    if not p.exists() or p.read_bytes() != payload.encode():
        tmp = work / 'state.new'
        tmp.unlink(missing_ok=True)
        create_private_file(tmp)
        tmp.write_bytes(payload.encode())
        fsync_file(tmp)
        replace(tmp, p)


def _validate_notices(migrations: Sequence[Migration]) -> None:
    for migration in migrations:
        for notice in migration.notices:
            if (notice.applies is None) == (notice.entries is None):
                raise ValueError(f'notice {notice.id}: expected exactly one of applies or entries')


def _units(migration: Migration, count: int) -> list[tuple[Step, int]]:
    return [(s, n) for s in migration.steps for n in (range(count) if s.scope == 'each-home' else (0,))]


def _interrupted(journal: Journal) -> dict[str, Owed]:
    """A HELD record survives automatic transaction abandonment, including between commands.

    A completed invocation, explicit baseline undo or finalize starts a fresh hold scope.
    """
    entries = {}
    last = None
    for r in journal.records:
        if r['type'] == 'TXN_BEGIN':
            last = r['txn'] if r['data'].get('last') else None
        elif r['type'] == 'HELD':
            item = Owed(**r['data']['owed'])
            entries[item.home] = item
        elif (r['type'] in ('HOLDS_DONE', 'FINALIZED')
              or (r['type'] == 'UNDO_DONE' and not r['data'].get('partial'))
              or (r['type'] == 'TXN_COMMITTED' and r['txn'] == last)):
            entries.clear()
    return entries


class Session:
    """Use only inside session(). A read-only session never upgrades itself to a writer."""

    def __init__(self, installation: Installation, create: bool, probe_dir: Path | None):
        self.installation = installation
        self.probe_dir = probe_dir
        self._create = create
        self._closed = False
        self._external: dict[int, tuple[Migration, tuple[ExternalLocation, ...]]] = {}

    def externals(self, migration: Migration) -> tuple[ExternalLocation, ...]:
        # Plan, preflight and execution share one answer from each lazy declaration.
        if id(migration) not in self._external:
            self._external[id(migration)] = migration, declarations(migration)
        return self._external[id(migration)][1]

    def _journal(self, *, write: bool = False) -> InstallationJournal:
        if self._closed:
            raise RuntimeError('installation session is closed')
        if write and not self._create:
            raise ReadOnlyViewError('read-only installation session')
        return InstallationJournal(self.installation.root)

    def status(self) -> Status:
        return _status(self._journal())

    def _read_holds(self) -> dict[str, Owed]:
        journal = self._journal()
        history = History(journal)
        if history.pending or history.undo or history.rollback_check:
            raise RecoveryRequiredError('recover the interrupted installation before planning')
        return _interrupted(journal)

    def plan(self, migrations: Sequence[Migration], *, evidence: Evidence) -> tuple[MigrationPlan, ...]:
        """Evaluate holds and needed only, on current data, without simulating earlier writes."""
        holds = self._read_holds()
        plans = []
        for m in migrations:
            with readonly_views(self.installation, probe_dir=self.probe_dir) as views:
                check_holds(m, views, holds)
                held = frozenset(holds)
                units = []
                for step, n in _units(m, len(views)):
                    ctx = Context(views[n], views, m.source, m.target, evidence,
                                  lambda d, t: None, None, held, self.externals(m))
                    units.append(UnitPlan(step.id, views[n].id, decision(step, ctx)))
                plans.append(MigrationPlan(m.source, m.target, tuple(units), held, self.externals(m)))
        return tuple(plans)

    def evaluate_notices(self, migrations: Sequence[Migration], *, evidence: Evidence) -> tuple[Owed, ...]:
        """Inspect notices in order, never invoking callbacks for held homes."""
        _validate_notices(migrations)
        holds = self._read_holds()
        owed = []
        for m in migrations:
            with readonly_views(self.installation, probe_dir=self.probe_dir) as views:
                check_holds(m, views, holds)
                owed.extend(holds.values())
                owed.extend(notice_entries(m, views, evidence, lambda d, t: None, frozenset(holds),
                                           self.externals(m) if m.notices else ()))
        return tuple(dict.fromkeys(owed))

    def _recover(self, journal: Journal, rollback: bool, reporter: Reporter | None) -> RecoveryOutcome | None:
        try:
            result = recover_locked(self.installation, journal, rollback)
        except Exception as exc:
            self._raise_pending(exc)
            raise
        _summary(journal)
        if result:
            if reporter:
                reporter.recovered(*result[:3])
            return RecoveryOutcome(*result)
        return None

    def _raise_pending(self, exc: Exception) -> None:
        # Re-read: an append can fail after fsync but before updating in-memory state.
        history = History(self._journal())
        if history.pending or history.undo or history.rollback_check:
            raise RecoveryRequiredError(f'recovery required: {exc}') from exc

    def recover(self, *, rollback: bool = False, reporter: Reporter) -> RecoveryOutcome | None:
        result = self._recover(self._journal(write=True), rollback, reporter)
        if result and result.outcome == 'completed' and result.owed is not None:
            reporter.run_finished(1, 1, result.owed)
        return result

    def run(self, migrations: Sequence[Migration], *, reporter: Reporter, evidence: Evidence) -> RunResult:
        """Commit each migration independently; resume durable holds until the invocation completes."""
        _validate_notices(migrations)
        journal = self._journal(write=True)
        recovered = self._recover(journal, False, reporter)
        holds = _interrupted(journal)
        owed = list(recovered.owed or ()) if recovered else []
        total = len(migrations)
        reporter.run_started(total, migrations[0].source if total else '',
                             migrations[-1].target if total else '')
        completed = 0
        try:
            for i, migration in enumerate(migrations, 1):
                units = _units(migration, len(self.installation.homes))
                reporter.migration_started(i, total, migration.source, migration.target, len(units))
                start = len(journal.records)
                try:
                    owed.extend(execute(self.installation, migration, units, reporter, evidence,
                                        journal, History(journal), holds, self.externals(migration),
                                        last=i == total))
                except Exception as exc:
                    reporter.migration_failed(i, total, str(exc))
                    self._raise_pending(exc)
                    if len(journal.records) > start and journal.records[-1]['type'] == 'TXN_ROLLED_BACK':
                        if holds:
                            journal.append('run', 'HOLDS_DONE', {})
                        key = f'{migration.source}__{migration.target}'
                        raise MigrationRolledBackError(key, exc) from exc
                    raise
                maintain(self.installation, journal)
                _summary(journal)
                completed += 1
                reporter.migration_committed(i, total)
        finally:
            owed = list(dict.fromkeys(owed))
            reporter.run_finished(completed, total, tuple(owed))
        return RunResult(completed, total, tuple(owed), recovered)

    def sealed_directories(self) -> tuple[Path, ...]:
        """Journal-owned seals still exactly as the journal left them (read-only)."""
        return journal_seals(self._journal())

    def rollback(self, *, force: bool = False, reporter: Reporter,
                 ready: Callable[[], None] | None = None) -> tuple[str, ...]:
        """``ready`` runs after validation, while journal-owned seals are open, before any undo."""
        journal = self._journal(write=True)
        was_undo = History(journal).undo
        recovered = self._recover(journal, False, reporter)
        if not History(journal).active:
            if recovered and was_undo and not was_undo[1]['partial'] and any(
                op['kind'] == 'EXTERNAL' for op in was_undo[1]['operations']
            ):
                return recovered.skipped_externals
            raise NoBaselineError('no retained baseline')
        try:
            skipped = rollback_locked(journal, force, ready)
        except Exception as exc:
            self._raise_pending(exc)
            raise
        maintain(self.installation, journal)
        _summary(journal)
        return skipped

    def finalize(self) -> None:
        journal = self._journal(write=True)
        self._recover(journal, False, None)
        journal.append('baseline', 'FINALIZED', {})
        maintain(self.installation, journal)
        _summary(journal)


@contextmanager
def session(installation: Installation, *, create: bool, probe_dir: Path | None = None) -> Iterator[Session]:
    """Hold one installation lock through discovery-dependent operations and final reporting.

    A pristine read-only inspection has no lock to acquire and is a snapshot, not a fence
    against the first writer. Mutating invocations must recheck under create=True.
    """
    with installation_lock(installation.root, create=create):
        current = Session(installation, create, probe_dir)
        try:
            yield current
        finally:
            current._closed = True


def run(installation: Installation, migrations: Sequence[Migration], *, reporter: Reporter,
        evidence: Evidence) -> RunResult:
    with session(installation, create=True) as s:
        return s.run(migrations, reporter=reporter, evidence=evidence)


def evaluate_notices(installation: Installation, migrations: Sequence[Migration], *,
                     evidence: Evidence, probe_dir: Path | None = None) -> tuple[Owed, ...]:
    """Return unique notices and holds on current data, with no transaction or recovery."""
    with session(installation, create=False, probe_dir=probe_dir) as s:
        return s.evaluate_notices(migrations, evidence=evidence)


def recover(installation: Installation, *, rollback: bool = False,
            reporter: Reporter) -> RecoveryOutcome | None:
    with session(installation, create=True) as s:
        return s.recover(rollback=rollback, reporter=reporter)


def rollback(installation: Installation, *, force: bool = False, reporter: Reporter) -> tuple[str, ...]:
    with session(installation, create=True) as s:
        try:
            return s.rollback(force=force, reporter=reporter)
        except NoBaselineError:
            # The legacy one-shot API promises an idempotent no-op after finalize.
            if not any(r['type'] == 'FINALIZED' for r in s._journal().records):
                raise
            return ()


def finalize(installation: Installation) -> None:
    with session(installation, create=True) as s:
        s.finalize()


def status(installation: Installation) -> Status:
    with session(installation, create=False) as s:
        return s.status()
