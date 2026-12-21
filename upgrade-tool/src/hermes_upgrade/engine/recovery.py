"""Derive state from the log; replay commit, inverse commit, and baseline undo."""

import errno
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NotRequired, TypedDict
from uuid import uuid4

from hermes_upgrade.engine.api import Owed, UpgradeError
from hermes_upgrade.engine.external import inverse_external, remove_external_parents, still_written
from hermes_upgrade.engine.home import Installation
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.staging import (
    Image,
    ModeChange,
    Operation,
    destination,
    origin,
    revert_read_grants,
)
from hermes_upgrade.engine.txn import (
    StampGrants,
    check_mode,
    cleanup_stage,
    complete,
    matches,
    present,
    release_stamp_grants,
    stamp,
)
from hermes_upgrade.lib.fsx import chmod_durable, fsync_dir, private_directory, remove_tree, replace

type Outcome = Literal['rolled-back', 'completed']
type Recovered = tuple[str, str, Outcome, tuple[Owed, ...] | None, tuple[str, ...]]


class Begin(TypedDict):
    source: str
    target: str
    version: str
    homes: list[str]


class Undo(TypedDict):
    operations: list[Operation]
    partial: str | None
    source: str
    target: str
    skipped_externals: NotRequired[list[str]]


class ChangedPathError(UpgradeError):
    """The current tree no longer matches the committed result."""


class History:
    """Fold the bound journal into its pending transaction, baseline, and unfinished undo."""

    def __init__(self, journal: Journal) -> None:
        self.begin: dict[str, Begin] = {}
        self.intents: dict[str, list[Operation]] = {}
        self.owed: dict[str, tuple[Owed, ...] | None] = {}
        self.done: dict[str, set[int]] = {}
        self.skipped: dict[str, list[str]] = {}
        self.active: list[str] = []
        self.written: dict[str, Image | None] = {}
        self.pending: str | None = None
        self.undo: tuple[str, Undo] | None = None
        self.pruned: set[str] = set()
        self.read_grants: dict[str, list[tuple[Path, ModeChange]]] = {}
        for r in journal.records:
            t, d = r['txn'], r['data']
            match r['type']:
                case 'TXN_BEGIN':
                    self.begin[t] = d
                    self.pending = t
                case 'READ_GRANT':
                    self.read_grants.setdefault(t, []).append((Path(d['path']), d['change']))
                case 'COMMIT_INTENT':
                    self.intents[t] = list(d['operations'])
                    self.owed[t] = tuple(Owed(**o) for o in d['owed']) if 'owed' in d else None
                case 'OP_DONE':
                    self.done.setdefault(t, set()).add(d['index'])
                    if 'skipped_external' in d:
                        self.skipped.setdefault(t, []).append(d['skipped_external'])
                    if 'directory_ids' in d:
                        op = self.intents[t][d['index']].copy()
                        op['directory_ids'] = d['directory_ids']
                        self.intents[t][d['index']] = op
                    if 'ino' in d:
                        op = self.intents[t][d['index']].copy()
                        if 'change' in op:
                            op['change'] = dict(op['change'], dev=d['dev'], ino=d['ino'])
                            self.intents[t][d['index']] = op
                case 'TXN_COMMITTED':
                    for op in self.intents.get(t, ()):
                        if op['kind'] == 'EXTERNAL':
                            op['image'] = d['external_written'][op['path']]
                    self.active.append(t)
                    self.pending = None
                    self.written.update(d['written'])
                case 'TXN_ROLLED_BACK':
                    self.pending = None
                case 'BACKUP_PRUNED':
                    self.pruned.add(d['backup'])
                case 'UNDO_INTENT':
                    self.undo = (t, d)
                case 'UNDO_DONE':
                    self.undo = None
                    if d.get('partial'):
                        self.pending = None
                    else:
                        self.active.clear()
                        self.written.clear()
                case 'FINALIZED':
                    self.active.clear()
                    self.written.clear()

    def baseline_ops(self) -> list[Operation]:
        """Return committed operations in chronological order since the last baseline reset."""
        return [op for t in self.active for op in self.intents[t]]


def mode_targets(ops: Sequence[Operation]) -> dict[Path, ModeChange]:
    """Only surviving chmod identities guard rollback; renames carry them along."""
    targets: dict[Path, ModeChange] = {}
    for op in ops:
        p = Path(op['path'])
        if op['kind'] == 'MOVE':
            dst = destination(op)
            targets = {dst / q.relative_to(p) if q.is_relative_to(p) else q: v
                       for q, v in targets.items()}
        elif op['kind'] in ('DELETE', 'REPLACE'):
            targets = {q: v for q, v in targets.items() if not q.is_relative_to(p)}
        if 'change' in op:
            targets[p] = op['change']
    return targets


def maintain(installation: Installation, journal: Journal) -> None:
    """Replay post-commit housekeeping: retain only first pre-images, then discard disposable stages."""
    h = History(journal)
    previous: list[Operation] = []
    external_paths = set()
    for op in h.baseline_ops():
        if ((op['kind'] in ('DELETE', 'REPLACE') and origin(Path(op['path']), previous) is None)
                or (op['kind'] == 'EXTERNAL' and op['path'] in external_paths and op['before'] is not None)):
            if op['backup'] not in h.pruned:
                journal.append('baseline', 'BACKUP_PRUNED', {'backup': op['backup']})
            remove_tree(Path(op['backup']))
        if op['kind'] == 'EXTERNAL':
            external_paths.add(op['path'])
        else:
            previous.append(op)
    work = installation.root / '.upgrade'
    for t in h.begin:
        cleanup_stage(work, journal, t)
        if t not in h.active:
            bases = {Path(op['base']) for op in h.intents.get(t, [])}
            bases.add(work / f'txn-{t}')
            for base in bases:
                remove_tree(base)


def _nonempty(path: Path, grant: StampGrants) -> bool:
    """List a created directory under its current mode, which may lack owner read (StampGrants)."""
    with grant(path, path.lstat()):
        return any(path.iterdir())


def inverse(op: Operation, grant: StampGrants) -> None:
    """Idempotently undo an applied or half-applied operation; consume retained pre-images last.

    Fingerprints and listings work under the modes found: an owned entry without owner read is
    read under a journaled temporary grant, released before the entry is moved.
    """
    path, backup, stage = Path(op['path']), Path(op['backup']), Path(op['stage'])
    kind = op['kind']
    targets = [path, destination(op)] if kind == 'MOVE' else [path]
    for target in targets:
        if target.parent.resolve() != target.parent:
            raise ChangedPathError(f'restore refused through redirected parent: {target.parent}')
    if kind == 'CHMOD':
        # A pruned replacement can leave no intermediate inode to chmod. The older
        # REPLACE/MOVE will restore the retained original, with its own permissions.
        if 'change' not in op:
            raise UpgradeError(f'missing chmod metadata: {path}')
        if present(path):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ChangedPathError(f'unsafe chmod target: {path}')
            chmod_durable(path, op['change']['before'])
        return
    private_directory(backup.parent, create=False)
    private_directory(stage.parent)
    if kind == 'MOVE':
        dst = destination(op)
        if (present(backup) and present(dst) and not present(path)
                and stamp(dst, grant=grant) == stamp(backup, grant=grant)):
            replace(dst, path)
        elif present(backup):
            # Forced undo may encounter a changed or missing MOVE destination.
            remove_tree(dst)
            remove_tree(path)
            replace(backup, path)
        elif present(dst):
            remove_tree(path)
            replace(dst, path)
    elif kind in ('REPLACE', 'DELETE') and present(backup):
        if present(path):
            remove_tree(stage)
            replace(path, stage)
        replace(backup, path)
    elif (kind == 'CREATE' or op.get('pruned')) and present(path) and not present(stage):
        if op.get('image', {}).get('kind') == 'dir' and _nonempty(path, grant):
            raise ChangedPathError(f'unexpected entries in created directory: {path}')
        replace(path, stage)
    for name in op['parents']:
        directory = Path(name)
        if op.get('force'):
            remove_tree(directory)
        elif directory.is_dir():
            try:
                directory.rmdir()
            except OSError as exc:
                if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                    raise
            else:
                fsync_dir(directory.parent)


def finish_undo(journal: Journal, h: History) -> tuple[str, ...]:
    """Resume the recorded undo, acknowledging individual operations before sealing it."""
    if h.undo is None:
        raise UpgradeError('missing undo intent')
    uid, plan = h.undo
    skipped = [*plan.get('skipped_externals', ()), *h.skipped.get(uid, ())]
    grant = StampGrants(journal, uid)
    for i, op in enumerate(plan['operations']):
        if i in h.done.get(uid, ()):
            continue
        done: dict = {'index': i}
        if op['kind'] == 'EXTERNAL':
            if not op.get('skip_external') and not inverse_external(op, baseline=plan['partial'] is None):
                skipped.append(op['path'])
                done['skipped_external'] = op['path']
        else:
            inverse(op, grant)
        journal.append(uid, 'OP_DONE', done)
    remove_external_parents(plan['operations'])
    if plan['partial'] and h.pending:
        journal.append(plan['partial'], 'TXN_ROLLED_BACK', {})
    journal.append(uid, 'UNDO_DONE', {'partial': plan['partial']})
    return tuple(sorted(skipped))


def start_undo(journal: Journal, ops: Sequence[Operation], partial: str | None, source: str,
               target: str, *, force: bool = False) -> tuple[str, ...]:
    """Write the entire reverse plan before the first destructive action."""
    h = History(journal)
    plan: list[Operation] = []
    first: dict[str, Operation] = {}
    last: dict[str, Operation] = {}
    parents: dict[str, set[str]] = {}
    directories: dict[str, dict[str, list[int]]] = {}
    if partial is None:
        for op in ops:
            if op['kind'] == 'EXTERNAL':
                path = op['path']
                first.setdefault(path, op)
                last[path] = op
                parents.setdefault(path, set()).update(op['parents'])
                directories.setdefault(path, {}).update(op.get('directory_ids', {}))
    skipped = []
    for op in reversed(ops):
        if partial is None and op['kind'] == 'EXTERNAL':
            path = op['path']
            if op is not last[path]:
                continue
            if not still_written(op):
                skipped.append(path)
                # Preserve directory cleanup even if the shared file was removed.
                op = dict(op, skip_external=True)
            else:
                op = dict(first[path], image=op['image'])
            op.update(parents=sorted(parents[path]), directory_ids=directories[path])
        undo = op.copy()
        undo.update(pruned=op['backup'] in h.pruned, force=force)
        plan.append(undo)
    data = dict(operations=plan, partial=partial, source=source, target=target)
    if skipped:
        data['skipped_externals'] = sorted(skipped)
    journal.append(uuid4().hex, 'UNDO_INTENT', data)
    return finish_undo(journal, History(journal))


def recover_locked(installation: Installation, journal: Journal,
                   rollback: bool) -> Recovered | None:
    """Restore the appropriate side of the commit point under the installation lock.

    A temporary fingerprint grant an interruption left open is restored first (StampGrants), so
    replay, undo and validation see the modes the commit recorded.
    """
    release_stamp_grants(journal)
    h = History(journal)
    result = None
    if h.undo:
        _, plan = h.undo
        skipped = finish_undo(journal, h)
        result = plan['source'], plan['target'], 'rolled-back', (), skipped
    elif h.pending:
        txn = h.pending
        source, target = h.begin[txn]['source'], h.begin[txn]['target']
        outcome: Outcome = 'rolled-back'
        if txn not in h.intents:
            cleanup_stage(installation.root / '.upgrade', journal, txn)
            # Before the intent only a journaled owner-read grant changed a live original.
            revert_read_grants(h.read_grants.get(txn, ()))
            journal.append(txn, 'TXN_ROLLED_BACK', {})
        elif rollback:
            # Only the first unacknowledged operation can be half-applied; every read grant
            # was applied before the intent, so it is undone even when not yet acknowledged.
            n = len(h.done.get(txn, ()))
            ops = [op for i, op in enumerate(h.intents[txn]) if i <= n or op.get('read_grant')]
            start_undo(journal, ops, txn, source, target)
        else:
            complete(journal, txn, h.intents[txn], h.done.get(txn, ()), h.written)
            outcome = 'completed'
        result = source, target, outcome, h.owed[txn] if outcome == 'completed' else (), ()
    maintain(installation, journal)
    return result


def rollback_locked(journal: Journal, force: bool) -> tuple[str, ...]:
    """Validate the committed tree before starting a single baseline-wide undo."""
    h = History(journal)
    if not h.active:
        return ()
    if not force:
        for path, change in mode_targets(h.baseline_ops()).items():
            if not check_mode(path, change):
                raise ChangedPathError(f'path changed since upgrade: {path}')
        # Validate under the committed modes, reading an owned entry without owner read under a
        # journaled temporary grant (released before the undo starts).
        grant = StampGrants(journal, 'baseline')
        for p, expected in h.written.items():
            if not matches(Path(p), expected, grant):
                raise ChangedPathError(f'path changed since upgrade: {p}')
    return start_undo(journal, h.baseline_ops(), None, h.begin[h.active[0]]['source'],
               h.begin[h.active[-1]]['target'], force=force)
