"""One migration, its verification boundary, and replayable rename operations."""

import hashlib
import json
import os
import sqlite3
from collections.abc import Callable, Collection, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from ruamel.yaml import YAML

from hermes_upgrade import __version__
from hermes_upgrade.engine.api import (
    Evidence,
    HomeView,
    Migration,
    Owed,
    Reporter,
    Step,
    UpgradeError,
    VerificationError,
)
from hermes_upgrade.engine.home import Installation, View
from hermes_upgrade.engine.journal import Journal, canonical
from hermes_upgrade.engine.staging import Image, Operation, Overlay, destination, origin
from hermes_upgrade.lib.fsx import (
    copy_file,
    copy_tree,
    fsync_dir,
    fsync_file,
    mkdir,
    remove_tree,
    replace,
    sha256_file,
)

if TYPE_CHECKING:
    from hermes_upgrade.engine.recovery import History


def stamp(path: Path) -> Image | None:
    """Fingerprint the entry itself, hashing directory names and child fingerprints recursively."""
    if path.is_symlink():
        data = os.fsencode(path.readlink())
        return {'size': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'kind': 'link'}
    if path.is_file():
        return {'size': path.stat().st_size, 'sha256': sha256_file(path)}
    if path.is_dir():
        entries = [(p.name, stamp(p)) for p in sorted(path.iterdir())]
        if any(v is None for _, v in entries):
            raise UpgradeError(f'unsupported or vanished directory entry in {path}')
        return {'size': sum(v['size'] for _, v in entries if v), 'sha256': hashlib.sha256(canonical(entries))
                .hexdigest(), 'kind': 'dir'}
    return None


def crash_op(index: int) -> None:
    """Test hook immediately after the first commit rename and before acknowledgement."""
    if os.environ.get('HERMES_UPGRADE_CRASH_IN_OP') == str(index):
        os._exit(70)


def present(path: Path) -> bool:
    """Test rename state without interpreting a relative or dangling symlink in a backup slot."""
    return path.exists(follow_symlinks=False)


def save_move(path: Path, backup: Path) -> None:
    """Retain the first MOVE pre-image independently of any later edits to its destination."""
    tmp = backup.with_name(backup.name + '.copy')
    remove_tree(tmp)
    if path.is_symlink():
        mkdir(tmp.parent)
        tmp.symlink_to(path.readlink(), target_is_directory=path.is_dir())
    else:
        (copy_tree if path.is_dir() else copy_file)(path, tmp)
    replace(tmp, backup)


def forward(op: Operation, index: int) -> None:
    """Idempotently complete a commit rename, including a REPLACE interrupted after its backup."""
    kind = op['kind']
    path, backup, stage = Path(op['path']), Path(op['backup']), Path(op['stage'])
    if kind in ('CREATE', 'REPLACE'):
        if 'image' not in op:
            raise UpgradeError(f'missing commit fingerprint: {path}')
        if present(stage):
            if stamp(stage) != op['image']:
                raise UpgradeError(f'staged content changed: {stage}')
            if kind == 'REPLACE' and not present(backup):
                replace(path, backup)
                crash_op(index)
            if present(path):
                raise UpgradeError(f'unexpected commit destination: {path}')
            replace(stage, path)
            if kind == 'CREATE':
                crash_op(index)
        elif stamp(path) != op['image']:
            raise UpgradeError(f'missing commit image: {path}')
    elif kind == 'MOVE':
        dst = destination(op)
        if present(path) and not present(dst):
            if op.get('keep_move') and not present(backup):
                save_move(path, backup)
            replace(path, dst)
            crash_op(index)
        elif not present(dst) or present(path):
            raise UpgradeError(f'ambiguous MOVE: {path}')
    elif present(path) and not present(backup):
        replace(path, backup)
        crash_op(index)
    elif not present(backup) or present(path):
        raise UpgradeError(f'ambiguous DELETE: {path}')


def complete(journal: Journal, txn: str, ops: Sequence[Operation], done: Collection[int],
             watched: Collection[str] = ()) -> None:
    """Apply unacknowledged operations, then seal the commit with post-state fingerprints."""
    for i, op in enumerate(ops):
        if i not in done:
            forward(op, i)
            journal.append(txn, 'OP_DONE', {'index': i})
    paths = {op['path'] for op in ops} | {op['dst'] for op in ops if 'dst' in op}
    paths.update(p for op in ops for p in op['parents'])
    changed = tuple(Path(q) for q in paths)
    paths.update(p for p in watched if any(q.is_relative_to(p) or Path(p).is_relative_to(q) for q in changed))
    journal.append(txn, 'TXN_COMMITTED', {'written': {p: stamp(Path(p)) for p in sorted(paths)}})


def verify(overlay: Overlay) -> None:
    """Check every staged document/store and durably fingerprint files before COMMIT_INTENT."""
    try:
        for p in sorted(overlay.stages):
            if p in overlay.stores:
                with closing(sqlite3.connect(p.as_uri() + '?immutable=1', uri=True, autocommit=True)) as db:
                    if (db.execute('pragma integrity_check').fetchall() != [('ok',)]
                            or db.execute('pragma foreign_key_check').fetchone() is not None):
                        raise VerificationError(f'store integrity check failed: {p.name}')
            if p.suffix.lower() == '.json':
                json.loads(p.read_bytes())
            if p.suffix.lower() in ('.yaml', '.yml'):
                YAML(typ='safe', pure=True).load(p.read_text(encoding='utf-8-sig'))
            fsync_file(p)
            fsync_dir(p.parent)
        for op in overlay.ops:
            if op['kind'] in ('REPLACE', 'CREATE'):
                image = stamp(Path(op['stage']))
                if image is None:
                    raise VerificationError(f'missing stage: {op["rel"]}')
                op['image'] = image
    except Exception as exc:
        raise VerificationError(str(exc)) from exc


@dataclass(slots=True)
class Context:
    home: HomeView
    homes: Sequence[HomeView]
    source: str
    target: str
    evidence: Evidence
    report_progress: Callable[[int, int], None]
    owed: list[Owed]

    def progress(self, done: int, total: int) -> None:
        """Forward substep progress without journaling it."""
        self.report_progress(done, total)

    @property
    def root(self) -> HomeView:
        """The root view has the same read/write capability as this unit."""
        return self.homes[0]

    def owe(self, kind: str, message: str) -> None:
        """Record an obligation only reported if this migration commits."""
        self.owed.append(Owed(f'{self.source}__{self.target}', self.home.id, kind, message))


def cleanup_stage(work: Path, journal: Journal, txn: str) -> None:
    """Remove local and external stages, preserving retained baseline backups."""
    remove_tree(work / 'probe' / txn)
    bases = {work / f'txn-{txn}'}
    for r in journal.records:
        if r['txn'] == txn:
            if r['type'] == 'STAGED':
                bases.add(Path(r['data']['base']))
            if r['type'] == 'COMMIT_INTENT':
                bases.update(Path(op['base']) for op in r['data']['operations'])
    for base in bases:
        remove_tree(base / 'stage')
        if base.is_dir() and not any(base.iterdir()):
            remove_tree(base)


def execute(installation: Installation, migration: Migration, units: Sequence[tuple[Step, int]],
            reporter: Reporter, evidence: Evidence, journal: Journal, watched: History) -> list[Owed]:
    """Apply and verify in isolation; abandon before intent, roll forward after intent."""
    txn = uuid4().hex
    overlay = Overlay(installation, journal, txn)
    views, readers = (tuple(View(h, overlay.work, overlay, readonly=ro) for h in installation.homes)
                      for ro in (False, True))
    journal.append(txn, 'TXN_BEGIN', dict(source=migration.source, target=migration.target,
                                          version=__version__, homes=[h.id for h in views]))
    owed: list[Owed] = []
    checks = []
    total = len(units)

    def context(homes: Sequence[HomeView], n: int) -> Context:
        return Context(homes[n], homes, migration.source, migration.target, evidence,
                       reporter.step_progress, owed)

    try:
        for i, (step, n) in enumerate(units, 1):
            reporter.step_started(i, total, step.title, views[n].id)
            needed = step.needed(context(readers, n))
            if needed:
                ctx = context(views, n)
                step.apply(ctx)
                if step.verify:
                    checks.append((step.verify, ctx))
            journal.append(txn, 'STEP_DONE', dict(step=step.id, home=views[n].id, skipped=not needed))
            reporter.step_finished(i, total, skipped=not needed)
        for view in (*readers, *views):
            view.close()
        overlay.close(checkpoint=True)
        for check, ctx in checks:
            check(ctx)
        for view in views:
            view.close()
        overlay.close(checkpoint=True)
        verify(overlay)
        bases = {overlay.work, *(Path(op['base']) for op in (*watched.baseline_ops(), *overlay.ops))}
        for op in overlay.ops:
            if op['kind'] in ('DELETE', 'MOVE') and any(b.is_relative_to(op['path']) for b in bases):
                raise UpgradeError(f'path contains a live upgrade workspace: {op["rel"]}')
        journal.append(txn, 'VERIFIED', {})
        reporter.committing(len(overlay.ops))
    except BaseException:
        for view in (*views, *readers):
            view.close()
        overlay.close()
        cleanup_stage(overlay.work, journal, txn)
        journal.append(txn, 'TXN_ROLLED_BACK', {})
        raise
    previous = watched.baseline_ops()
    for op in overlay.ops:
        if op['kind'] == 'MOVE':
            op['keep_move'] = origin(Path(op['path']), previous) is not None
        previous.append(op)
    journal.append(txn, 'COMMIT_INTENT', {'operations': overlay.ops})
    complete(journal, txn, overlay.ops, set(), watched.written)
    return owed
