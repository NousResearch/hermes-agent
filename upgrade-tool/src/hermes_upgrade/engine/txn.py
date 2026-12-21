"""One migration, its verification boundary, and replayable rename operations."""

import hashlib
import json
import os
import sqlite3
import stat
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import AbstractContextManager, closing, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from ruamel.yaml import YAMLError

from hermes_upgrade import __version__
from hermes_upgrade.engine.api import (
    Evidence,
    HomeView,
    Migration,
    Owed,
    ReadOnlyViewError,
    Reporter,
    Step,
    UpgradeError,
    VerificationError,
)
from hermes_upgrade.engine.external import (
    DeclaredView,
    ExternalLocation,
    ExternalStage,
    forward_external,
    still_written,
)
from hermes_upgrade.engine.home import Installation, View, reader
from hermes_upgrade.engine.journal import Journal, canonical
from hermes_upgrade.engine.staging import (
    Image,
    ModeChange,
    Operation,
    Overlay,
    destination,
    origin,
    revert_read_grants,
)
from hermes_upgrade.engine.versions import index_of
from hermes_upgrade.lib import yamlio
from hermes_upgrade.lib.fsx import (
    chmod_durable,
    copy_file,
    copy_tree,
    fsync_dir,
    fsync_file,
    mkdir,
    private_directory,
    remove_tree,
    replace,
    sha256_file,
)

if TYPE_CHECKING:
    from hermes_upgrade.engine.recovery import History


class StampGrants:
    """Journaled temporary owner access for fingerprinting an owned entry under its final mode.

    A committed fingerprint is taken, replayed and validated under the mode the pair leaves, which
    may lack owner read (a 0300 cache directory the release writes into, a file without owner
    read). The owner may always change that mode, so the engine does, durably journaled: a
    ``STAMP_GRANT`` record (path, identity, mode before and after) precedes the chmod adding owner
    read (and search, for a directory), and ``STAMP_RELEASED`` follows the restore of the exact
    mode found. Every recovery first restores a grant without its release
    (``release_stamp_grants``), before it replays, undoes or validates anything. The recorded
    image keeps the mode found, never the granted one. Another user's entry, a privileged process
    and a read-only filesystem get no grant: the read fails as before.
    """

    def __init__(self, journal: Journal, txn: str) -> None:
        self.journal = journal
        self.txn = txn

    @contextmanager
    def __call__(self, path: Path, st: os.stat_result) -> Iterator[None]:
        need = stat.S_IRUSR | (stat.S_IXUSR if stat.S_ISDIR(st.st_mode) else 0)
        if (os.name == 'nt' or os.geteuid() == 0 or st.st_uid != os.geteuid()
                or st.st_mode & need == need or not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode))
                or os.statvfs(path).f_flag & os.ST_RDONLY):
            yield
            return
        before = stat.S_IMODE(st.st_mode)
        change = ModeChange(before=before, after=before | need, dev=st.st_dev, ino=st.st_ino,
                            directory=stat.S_ISDIR(st.st_mode))
        record = self.journal.append(self.txn, 'STAMP_GRANT', {'path': str(path), 'change': change})
        try:
            chmod_durable(path, change['after'])
            yield
        finally:
            restore_stamp_grant(path, change)
            self.journal.append(self.txn, 'STAMP_RELEASED', {'grant': record['seq']})


def restore_stamp_grant(path: Path, change: ModeChange) -> None:
    """Put back the mode found, only on the identified inode and only while it has the grant."""
    try:
        st = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return
    kind = stat.S_ISDIR if change['directory'] else stat.S_ISREG
    if (kind(st.st_mode) and (st.st_dev, st.st_ino) == (change['dev'], change['ino'])
            and stat.S_IMODE(st.st_mode) == change['after']):
        chmod_durable(path, change['before'])


def release_stamp_grants(journal: Journal) -> None:
    """Restore every journaled stamp grant an interruption left without its release."""
    open_grants: dict[int, dict] = {}
    for r in journal.records:
        if r['type'] == 'STAMP_GRANT':
            open_grants[r['seq']] = r
        elif r['type'] == 'STAMP_RELEASED':
            open_grants.pop(r['data']['grant'], None)
    for seq, r in sorted(open_grants.items(), reverse=True):
        restore_stamp_grant(Path(r['data']['path']), r['data']['change'])
        journal.append(r['txn'], 'STAMP_RELEASED', {'grant': seq})


type Grant = Callable[[Path, os.stat_result], AbstractContextManager[None]]


def _access(path: Path, st: os.stat_result, grant: Grant | None) -> AbstractContextManager[None]:
    return nullcontext() if grant is None else grant(path, st)


def stamp(path: Path, known: dict[Path, Image] | None = None, *, modes: bool = True,
          grant: Grant | None = None) -> Image | None:
    """Fingerprint an entry, reusing verified final file images inside directory fingerprints.

    With ``grant`` (StampGrants), an owned entry without owner read is read under a journaled
    temporary grant; the image records the mode found.
    """
    if known is not None and path in known:
        return known[path]
    if path.is_symlink():
        data = os.fsencode(path.readlink())
        return {'size': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'kind': 'link'}
    image: Image
    st = path.stat() if path.exists() else None
    if st is not None and stat.S_ISREG(st.st_mode):
        with _access(path, st, grant):
            image = {'size': st.st_size, 'sha256': sha256_file(path)}
    elif st is not None and stat.S_ISDIR(st.st_mode):
        # Children are stamped inside the grant: without owner search they cannot be reached.
        with _access(path, st, grant):
            entries = [(p.name, stamp(p, known, modes=modes, grant=grant)) for p in sorted(path.iterdir())]
        if any(v is None for _, v in entries):
            raise UpgradeError(f'unsupported or vanished directory entry in {path}')
        image = {'size': sum(v['size'] for _, v in entries if v),
                 'sha256': hashlib.sha256(canonical(entries)).hexdigest(), 'kind': 'dir'}
    else:
        return None
    if modes and os.name != 'nt':
        image['mode'] = st.st_mode & 0o7777
    return image


def matches(path: Path, expected: Image | None, grant: Grant | None = None) -> bool:
    # Old directory hashes recursively omitted modes too.
    return stamp(path, modes=expected is not None and 'mode' in expected, grant=grant) == expected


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
        raw = os.readlink(path)  # noqa: PTH115 -- preserve literal link spelling on rollback
        tmp.symlink_to(raw, target_is_directory=path.is_dir())
    else:
        (copy_tree if path.is_dir() else copy_file)(path, tmp)
    replace(tmp, backup)


def check_mode(path: Path, change: ModeChange, *, pending: bool = False) -> bool:
    """Check only the inode we touched, never hash a directory containing the live journal."""
    try:
        st = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    mode = stat.S_IMODE(st.st_mode)
    expected_kind = stat.S_ISDIR if change['directory'] else stat.S_ISREG
    return (expected_kind(st.st_mode)
            and (change['ino'] is None or (st.st_dev, st.st_ino) == (change['dev'], change['ino']))
            and (mode == change['after'] or (pending and mode == change['before'])))


def forward(op: Operation, index: int, *, replay: bool = True, grant: Grant | None = None) -> None:
    """Idempotently complete a commit rename, including a REPLACE interrupted after its backup."""
    kind = op['kind']
    path, backup, stage = Path(op['path']), Path(op['backup']), Path(op['stage'])
    if kind == 'EXTERNAL':
        forward_external(op, lambda: crash_op(index))
        return
    if kind == 'CHMOD':
        if 'change' not in op:
            raise UpgradeError(f'missing chmod metadata: {path}')
        if path.parent.resolve() != path.parent or not check_mode(path, op['change'], pending=True):
            raise UpgradeError(f'changed chmod target: {path}')
        chmod_durable(path, op['change']['after'])
        crash_op(index)
        return
    private_directory(stage.parent, create=False)
    private_directory(backup.parent, create=kind != 'CREATE')
    if kind in ('CREATE', 'REPLACE'):
        if 'image' not in op:
            raise UpgradeError(f'missing commit fingerprint: {path}')
        if present(stage):
            if replay and not matches(stage, op['image']):
                raise UpgradeError(f'staged content changed: {stage}')
            if kind == 'REPLACE' and not present(backup):
                replace(path, backup)
                crash_op(index)
            if present(path):
                raise UpgradeError(f'unexpected commit destination: {path}')
            replace(stage, path)
            if kind == 'CREATE':
                crash_op(index)
        elif not matches(path, op['image'], grant):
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
             watched: Collection[str] = (), *, replay: bool = True) -> None:
    """Apply unacknowledged operations, then seal the commit with post-state fingerprints.

    Fingerprints are taken under the final modes; an owned entry they cannot read is read under a
    journaled temporary grant (StampGrants), released before TXN_COMMITTED.
    """
    grant = StampGrants(journal, txn)
    images: dict[Path, Image] = {}
    external_images: dict[str, Image] = {}
    for i, op in enumerate(ops):
        path = Path(op['path'])
        if op['kind'] == 'EXTERNAL':
            if i not in done:
                forward(op, i, replay=replay)
                data: dict = {'index': i}
                if op['parents']:
                    identities = {}
                    for parent in op['parents']:
                        info = Path(parent).lstat()
                        identities[parent] = [info.st_dev, info.st_ino]
                    data['directory_ids'] = identities
                journal.append(txn, 'OP_DONE', data)
            if replay and not still_written(op):
                raise UpgradeError(f'installed external image changed: {path}')
            external_images[op['path']] = op['image']
            continue
        if op['kind'] == 'MOVE':
            dst = destination(op)
            images = {dst / p.relative_to(path) if p.is_relative_to(path) else p: image
                      for p, image in images.items()}
        else:
            if op['kind'] == 'DELETE':
                images = {p: image for p, image in images.items() if not p.is_relative_to(path)}
            if 'image' in op:
                images[path] = op['image']
        if i not in done:
            forward(op, i, replay=replay, grant=grant)
            done_data = {'index': i}
            if 'change' in op and op['change']['ino'] is None:
                # An implicit parent first acquires its identity during commit.
                st = path.lstat()
                done_data.update(dev=st.st_dev, ino=st.st_ino)
            journal.append(txn, 'OP_DONE', done_data)
    known: dict[Path, Image] = {}
    for path, image in images.items():
        if image.get('kind') == 'dir':
            # Children may have been added after this directory's empty CREATE image.
            if replay and (not path.is_dir() or path.is_symlink() or (
                'mode' in image and path.stat().st_mode & 0o7777 != image['mode']
            )):
                raise UpgradeError(f'installed directory changed: {path}')
        else:
            if replay and not matches(path, image, grant):
                raise UpgradeError(f'installed commit image changed: {path}')
            if os.name == 'nt' or 'mode' in image:
                known[path] = image
    paths = {op['path'] for op in ops if op['kind'] not in ('CHMOD', 'EXTERNAL')}
    paths.update(op['dst'] for op in ops if 'dst' in op)
    for op in ops:
        # A grant's mode is transient: its settling CHMOD (or the replacement) is checked instead.
        if op['kind'] == 'CHMOD' and not (op.get('read_grant') or op.get('sync_grant') == 'open') and (
            'change' not in op or not check_mode(Path(op['path']), op['change'])
        ):
            raise UpgradeError(f'installed mode changed: {op["path"]}')
    paths.update(p for op in ops if op['kind'] != 'EXTERNAL' for p in op['parents'])
    changed = tuple(Path(q) for q in paths)
    # Refresh content stamps for previously written entries and their ancestors only. A directory
    # sync grant ends with the mode it found, so it changes nothing to refresh.
    paths.update(p for p in watched if any(op['kind'] == 'CHMOD' and not op.get('sync_grant')
                                          and Path(op['path']).is_relative_to(p) for op in ops))
    paths.update(p for p in watched if any(q.is_relative_to(p) or Path(p).is_relative_to(q) for q in changed))
    data = {'written': {p: stamp(Path(p), known, grant=grant) for p in sorted(paths)}}
    if external_images:
        data['external_written'] = external_images
    journal.append(txn, 'TXN_COMMITTED', data)


class PreexistingStoreDamage(UpgradeError):
    """The original store, not just its staged copy, fails SQLite integrity checking."""


def _integrity_problem(db: sqlite3.Connection) -> str | None:
    """Return SQLite's first diagnostic, including corruption preventing the check from running."""
    try:
        rows = db.execute('PRAGMA integrity_check').fetchall()
    except sqlite3.DatabaseError as exc:
        return str(exc)
    return None if rows == [('ok',)] else str(rows[:1])


def _check_original_integrity(overlay: Overlay, stage: Path) -> None:
    """Classify a staged integrity failure without ever opening the original for writing."""
    original = overlay.stages[stage]
    if original is None:
        return
    try:
        with closing(reader(original, overlay.work / 'probe' / overlay.txn)) as db:
            problem = _integrity_problem(db)
    except sqlite3.DatabaseError as exc:
        problem = str(exc)
    if problem is not None:
        raise PreexistingStoreDamage(f'{original}: damaged before the upgrade: {problem}')


def _identifier(name: str) -> str:
    """Quote an identifier read from SQLite's schema, never an SQL fragment."""
    return '"' + name.replace('"', '""') + '"'


def _primary_key(db: sqlite3.Connection, table: str) -> list[str]:
    return [r[0] for r in db.execute('SELECT name FROM pragma_table_info(?) WHERE pk > 0 ORDER BY pk',
                                     (table,))]


def _orphan_keys(db: sqlite3.Connection, table: str, parent: str, fk: int) -> set[tuple]:
    """SQLite reports NULL rowid for WITHOUT ROWID tables. Recover the actual orphan PKs."""
    pairs = db.execute('SELECT "from", "to" FROM pragma_foreign_key_list(?) WHERE id=? ORDER BY seq',
                       (table, fk)).fetchall()
    child_columns = ['c.' + _identifier(c) for c, _ in pairs]
    clauses = [f'{col} IS NOT NULL' for col in child_columns]
    if db.execute('SELECT 1 FROM pragma_table_list WHERE name=? COLLATE NOCASE', (parent,)).fetchone():
        parent_columns = [p for _, p in pairs] if pairs[0][1] is not None else _primary_key(db, parent)
        # Parent collation and affinity govern FK comparisons. Unary + removes child column affinity.
        match = ' AND '.join(f'p.{_identifier(p)} = +{c}' for p, c in zip(parent_columns, child_columns,
                                                                          strict=True))
        clauses.append(f'NOT EXISTS (SELECT 1 FROM {_identifier(parent)} AS p WHERE {match})')
    keys = ', '.join('c.' + _identifier(k) for k in _primary_key(db, table))
    return set(db.execute(f'SELECT {keys} FROM {_identifier(table)} AS c WHERE ' + ' AND '.join(clauses)))


def _violations(db: sqlite3.Connection) -> set[tuple]:
    """Compare row identities, not SQLite's constraint ordinal (which may change on rebuild)."""
    result = set()
    rows: dict[tuple[str, str, int], set] = {}
    for table, rowid, parent, fk in db.execute('PRAGMA foreign_key_check'):
        rows.setdefault((table, parent, fk), set()).add(rowid)
    for (table, parent, fk), rowids in rows.items():
        pairs = db.execute('SELECT "from", "to" FROM pragma_foreign_key_list(?) WHERE id=? ORDER BY seq',
                           (table, fk)).fetchall()
        columns = tuple(c for c, _ in pairs)
        targets = tuple(p for _, p in pairs) if pairs[0][1] is not None else tuple(_primary_key(db, parent))
        declaration = (table, columns, parent, targets)
        keys = _orphan_keys(db, table, parent, fk) if None in rowids else rowids
        result.update((declaration, key) for key in keys)
    return result


def _verify_store(overlay: Overlay, stage: Path) -> None:
    """Require strict staged integrity and reject only newly introduced foreign-key violations."""
    with closing(sqlite3.connect(stage.as_uri() + '?immutable=1', uri=True, autocommit=True)) as db:
        problem = _integrity_problem(db)
        if problem:
            _check_original_integrity(overlay, stage)
            raise VerificationError(f'{stage.name}: integrity check failed: {problem}')
        new = _violations(db)
    original = overlay.stages[stage]
    if new and original is not None:
        with closing(reader(original, overlay.work / 'probe' / overlay.txn)) as db:
            new.difference_update(_violations(db))
    if new:
        violation = min(new, key=repr)
        raise VerificationError(f'{stage.name}: new foreign key violation (child, parent, row): {violation}')


def _verify_document(stage: Path, original: Path | None) -> None:
    """Use the same parser for both images; a previously malformed document is exempt."""
    suffix = stage.suffix.lower()
    if suffix not in ('.json', '.yaml', '.yml'):
        return

    def parse(path: Path) -> None:
        if suffix == '.json':
            json.loads(path.read_bytes())
        else:
            yamlio.load(path.read_text(encoding='utf-8-sig'))

    if original is not None:
        try:
            parse(original)
        except (ValueError, YAMLError):
            return
    parse(stage)


def _can_keep_sidecars(overlay: Overlay, op: Operation) -> bool:
    """Never strand a WAL if a later edit moves its main file or reuses a sidecar name."""
    sides = overlay.sidecar_deletes.get(Path(op['stage']))
    if not sides:
        return True
    main = Path(op['path'])
    return (overlay.lookup(main) == Path(op['stage'])
            and all(overlay.lookup(Path(side['path'])) is None for side in sides))


def verify(overlay: Overlay) -> None:
    """Compare stages with their actual pre-images and durably fingerprint before COMMIT_INTENT."""
    try:
        for p, original in overlay.stages.items():
            if p.is_symlink() or (p not in overlay.directories and not p.is_file()):
                raise VerificationError(f'invalid staged entry: {p.name}')
            if p in overlay.stores:
                _verify_store(overlay, p)
            if p in overlay.directories:
                if p.is_symlink() or not p.is_dir() or any(p.iterdir()):
                    raise VerificationError(f'not an empty staged directory: {p.name}')
                fsync_dir(p)
                fsync_dir(p.parent)
                continue
            if p not in overlay.verbatim and not overlay.text_verified(p):
                _verify_document(p, original)
            fsync_file(p)
            if p in overlay.preimages:
                _, mode = overlay.preimages[p]
                # Only private copies temporarily gain owner-write. Respect a
                # migration's explicit POSIX mode instead of restoring over it.
                if not mode & stat.S_IWUSR and p not in overlay.chmod_stages:
                    if os.name == 'nt':
                        p.chmod(stat.S_IREAD)
                    elif stat.S_IMODE(p.stat().st_mode) == mode | stat.S_IWUSR:
                        chmod_durable(p, mode)
            fsync_dir(p.parent)
        omit = set()
        for op in overlay.ops:
            if op['kind'] in ('REPLACE', 'CREATE'):
                stage = Path(op['stage'])
                image = stamp(stage)
                if image is None:
                    raise VerificationError(f'missing stage: {op["rel"]}')
                if stage in overlay.preimages:
                    digest, mode = overlay.preimages[stage]
                    if (image['sha256'] == digest and image.get('mode', mode) == mode
                            and _can_keep_sidecars(overlay, op)):
                        # Keep the original inode, timestamps and any existing
                        # sidecars as one unit. Never filter CREATE or MOVE.
                        omit.add(op['stage'])
                        omit.update(side['stage'] for side in overlay.sidecar_deletes.get(stage, ()))
                        continue
                op['image'] = image
                if stage in overlay.chmod_stages:
                    st = stage.stat()
                    mode = stat.S_IMODE(st.st_mode)
                    # No inverse chmod: the rename itself restores the original inode.
                    op['change'] = ModeChange(before=mode, after=mode, dev=st.st_dev,
                                              ino=st.st_ino, directory=stage in overlay.directories)
        overlay.ops = [op for op in overlay.ops if op['stage'] not in omit]
    except UpgradeError:
        raise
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
    owed: list[Owed] | None
    held: frozenset[str] = frozenset()
    externals: tuple[ExternalLocation, ...] = ()
    external_stage: ExternalStage | None = None

    def external(self, external_id: str) -> DeclaredView:
        readonly = self.owed is None or self.home.id in self.held
        for entry in self.externals:
            if entry.id == external_id:
                return DeclaredView(entry, self.external_stage, readonly)
        raise KeyError(external_id)

    def progress(self, done: int, total: int) -> None:
        """Forward substep progress without journaling it."""
        self.report_progress(done, total)

    @property
    def root(self) -> HomeView:
        """The root view has the same read/write capability as this unit."""
        return self.homes[0]

    def owe(self, kind: str, message: str) -> None:
        """Record an obligation only reported if this migration commits."""
        if self.owed is None:
            raise ReadOnlyViewError(self.home.id)
        self.owed.append(Owed(f'{self.source}__{self.target}', self.home.id, kind, message))


def notice_entries(migration: Migration, readers: Sequence[HomeView], evidence: Evidence,
                   progress: Callable[[int, int], None], held: frozenset[str],
                   externals: tuple[ExternalLocation, ...], stage: ExternalStage | None = None) -> list[Owed]:
    """Use the same read-only notice context with or without a transaction."""
    owed = []
    for notice in migration.notices:
        for view in readers if notice.scope == 'each-home' else readers[:1]:
            if view.id in held:
                continue
            if notice.entries is not None:
                ctx = Context(view, readers, migration.source, migration.target, evidence,
                              progress, None, held, externals, stage)
                entries = notice.entries(ctx)
            else:
                assert notice.applies is not None
                entries = [(notice.kind, notice.message)] if notice.applies(view) else []
            owed.extend(Owed(f'{migration.source}__{migration.target}', view.id, k, m) for k, m in entries)
    return owed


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
        private_directory(base / 'stage', create=False)
        remove_tree(base / 'stage')
        if base.is_dir() and not any(base.iterdir()):
            remove_tree(base)


def later(evidence: Evidence, home: str, datum: str, target: str) -> bool:
    if predicate := getattr(evidence, 'later_than', None):
        return predicate(home, datum, target)
    level = evidence.level(home, datum)
    return level is not None and index_of(level) > index_of(target)


def check_holds(migration: Migration, readers: Sequence[HomeView], holds: dict[str, Owed],
                record: Callable[[Owed], None] | None = None,
                writers: Sequence[View] | None = None, evidence: Evidence | None = None) -> None:
    """The first matching reason wins. Root data is shared: it cannot be withheld safely.

    With the transaction's writable views, a hold's ``repairs`` are staged as chmods first, so
    ``applies`` judges the original as the release repairs it before opening (Overlay.grant_read);
    a held home's repairs are undone again. Repairs belong to the hold's datum: a home whose
    datum the evidence shows newer than the target gets none (and so no read grant either).
    """
    for i, view in enumerate(readers):
        if view.id in holds:
            continue
        for hold in migration.holds:
            if writers is not None and hold.repairs is not None and not (
                hold.datum is not None and evidence is not None
                and later(evidence, view.id, hold.datum, migration.target)
            ):
                for rel, mode in hold.repairs(view).items():
                    writers[i].chmod(rel, mode)
            message = hold.applies(view)
            if message is None:
                continue
            reason = f'{hold.id}: {message}'
            if writers is not None and (overlay := writers[i].overlay) is not None:
                overlay.release_home(writers[i].home)
            if view.is_root:
                raise UpgradeError(f'cannot upgrade root: {reason}')
            entry = Owed(f'{migration.source}__{migration.target}', view.id, 'held', reason)
            if record:
                record(entry)
            holds[view.id] = entry
            break


def decision(step: Step, ctx: Context) -> Literal['needed', 'not-needed', 'level', 'held']:
    if ctx.home.id in ctx.held:
        return 'held'
    if step.datum is not None and later(ctx.evidence, ctx.home.id, step.datum, ctx.target):
        return 'level'
    return 'needed' if step.needed(ctx) else 'not-needed'


def execute(installation: Installation, migration: Migration, units: Sequence[tuple[Step, int]],
            reporter: Reporter, evidence: Evidence, journal: Journal, watched: History,
            holds: dict[str, Owed], externals: tuple[ExternalLocation, ...], *, last: bool) -> list[Owed]:
    """Apply and verify in isolation; abandon before intent, roll forward after intent."""
    txn = uuid4().hex
    overlay = Overlay(installation, journal, txn)
    external_stage = ExternalStage(installation, overlay)
    views, readers = (tuple(View(h, overlay.work, overlay, readonly=ro) for h in installation.homes)
                      for ro in (False, True))
    journal.append(txn, 'TXN_BEGIN', dict(source=migration.source, target=migration.target,
                                          version=__version__, homes=[h.id for h in views], last=last))
    owed: list[Owed] = []
    checks = []
    total = len(units)

    def context(homes: Sequence[HomeView], n: int) -> Context:
        return Context(homes[n], homes, migration.source, migration.target, evidence,
                       reporter.step_progress, None if homes is readers else owed, held,
                       externals, external_stage)

    def record(entry: Owed) -> None:
        journal.append(txn, 'HELD', {'owed': asdict(entry)})

    try:
        check_holds(migration, readers, holds, record, views, evidence)
        held = frozenset(holds)
        owed.extend(holds.values())
        overlay.withheld = tuple(h.path for h in installation.homes if h.id in held)
        for view in views:
            if view.id in held:
                view.readonly = True
        for i, (step, n) in enumerate(units, 1):
            reporter.step_started(i, total, step.title, views[n].id)
            needed = decision(step, context(readers, n)) == 'needed'
            if needed:
                ctx = context(views, n)
                step.apply(ctx)
                if step.verify:
                    checks.append((step.verify, ctx))
            journal.append(txn, 'STEP_DONE', dict(step=step.id, home=views[n].id, skipped=not needed))
            reporter.step_finished(i, total, skipped=not needed)
        owed.extend(notice_entries(migration, readers, evidence, reporter.step_progress, held,
                                   externals, external_stage))
        for view in (*readers, *views):
            view.close()
        overlay.close(checkpoint=True)
        for check, ctx in checks:
            check(ctx)
        for view in views:
            view.close()
        overlay.close(checkpoint=True)
        verify(overlay)
        overlay.seal_modes()
        prior = watched.baseline_ops()
        external_stage.seal(prior)
        external_paths = [Path(op['path']) for op in prior if op['kind'] == 'EXTERNAL']
        for op in overlay.ops:
            if op['kind'] == 'EXTERNAL':
                continue
            endpoints = (Path(op['path']), Path(op.get('dst', op['path'])))
            if any(p.is_relative_to(q) or q.is_relative_to(p) for p in external_paths for q in endpoints):
                raise UpgradeError(f'home operation overlaps a retained external: {op["rel"]}')
        bases = {overlay.work, *(Path(op['base']) for op in (*watched.baseline_ops(), *overlay.ops))}
        for op in overlay.ops:
            if op['kind'] in ('DELETE', 'MOVE') and any(b.is_relative_to(op['path']) for b in bases):
                raise UpgradeError(f'path contains a live upgrade workspace: {op["rel"]}')
        journal.append(txn, 'VERIFIED', {})
        reporter.committing(len(overlay.ops))
    except BaseException as exc:
        for view in (*views, *readers):
            view.close()
        overlay.close()
        try:
            # SQLite may discover a broken page during apply/checkpoint, before verification.
            if isinstance(exc, sqlite3.DatabaseError) and getattr(exc, 'sqlite_errorcode', 0) & 255 in (
                sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB,
            ):
                for stage in overlay.stores:
                    _check_original_integrity(overlay, stage)
        finally:
            cleanup_stage(overlay.work, journal, txn)
            if externals:
                remove_tree(external_stage.base)
            try:
                revert_read_grants((p, grant) for p, (_, _, grant) in overlay.read_grants.items())
            except OSError as error:
                # Without TXN_ROLLED_BACK, recovery restores the grants at the next start.
                exc.add_note(f'owner-read grant not restored yet: {error}')
            else:
                journal.append(txn, 'TXN_ROLLED_BACK', {})
        raise
    previous = watched.baseline_ops()
    for op in overlay.ops:
        if op['kind'] == 'MOVE':
            op['keep_move'] = origin(Path(op['path']), previous) is not None
        if op['kind'] != 'EXTERNAL':
            previous.append(op)
    owed = list(dict.fromkeys(owed))
    journal.append(txn, 'COMMIT_INTENT', {'operations': overlay.ops, 'owed': [asdict(o) for o in owed]})
    complete(journal, txn, overlay.ops, set(), watched.written, replay=False)
    return owed
