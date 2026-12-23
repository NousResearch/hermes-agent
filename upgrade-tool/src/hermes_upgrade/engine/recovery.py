"""Replay the journal; undo renames the original back when still available.

A MOVE copy is only a fallback when the original cannot supply the baseline;
its permission bits and timestamps are retained even though its inode differs.
"""

import errno
import json
import os
import stat
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import Literal, NotRequired, TypedDict
from uuid import uuid4

from hermes_upgrade.engine import dirmeta, ownership, winacl
from hermes_upgrade.engine import txn as transaction
from hermes_upgrade.engine.api import Owed, UpgradeError
from hermes_upgrade.engine.external import inverse_external, remove_external_parents, still_written
from hermes_upgrade.engine.home import Installation
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.staging import (
    Image,
    ModeChange,
    Operation,
    covering,
    destination,
    entry_id,
    holds,
    inode,
    revert_read_grants,
    revert_search_grants,
)
from hermes_upgrade.engine.txn import (
    ContentGrants,
    StampGrants,
    acl_digest,
    acl_entry,
    acl_owed,
    check_mode,
    cleanup_stage,
    close_seals,
    complete,
    matches,
    open_seals,
    present,
    release_stamp_grants,
    remove_private_tree,
    save_move,
    stamp,
    write_into,
)
from hermes_upgrade.lib.fsx import (
    chmod_durable,
    copy_file,
    discard_tree,
    fsync_dir,
    private_directory,
    remove_tree,
    replace,
)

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


def _read_owed(row: dict) -> Owed:
    if identity := row.get('identity'):
        row = dict(row, identity=tuple(identity))
    return Owed(**row)


class History:
    """Fold the bound journal into its pending transaction, baseline, and unfinished undo."""

    def __init__(self, journal: Journal) -> None:
        self.begin: dict[str, Begin] = {}
        self.intents: dict[str, list[Operation]] = {}
        self.owed: dict[str, tuple[Owed, ...] | None] = {}
        self.done: dict[str, set[int]] = {}
        self.acl_failed: dict[str, dict[int, list[str]]] = {}
        self.skipped: dict[str, list[str]] = {}
        self.active: list[str] = []
        self.written: dict[str, Image | None] = {}
        self.recorded: dict[str, dict[str, Image | None]] = {}  # txn -> its own TXN_COMMITTED images
        self.pending: str | None = None
        self.undo: tuple[str, Undo] | None = None
        self.rollback_check: tuple[str, dict[Path, ModeChange]] | None = None
        self.pruned: set[str] = set()
        self.read_grants: dict[str, list[tuple[Path, ModeChange]]] = {}
        self.search_grants: dict[str, list[tuple[Path, ModeChange]]] = {}
        self.undo_parents: dict[str, dict[int, dict[str, list[int]]]] = {}
        # Verification grants (txn.ContentGrants) not yet restored: txn -> path -> change.
        self.verify_grants: dict[str, dict[Path, ModeChange]] = {}
        for r in journal.records:
            t, d = r['txn'], r['data']
            match r['type']:
                case 'TXN_BEGIN':
                    self.begin[t] = d
                    self.pending = t
                case 'READ_GRANT' if d.get('verify'):
                    self.verify_grants.setdefault(t, {})[Path(d['path'])] = d['change']
                case 'READ_GRANT':
                    self.read_grants.setdefault(t, []).append((Path(d['path']), d['change']))
                case 'READ_GRANT_RESTORED':
                    if (open_grants := self.verify_grants.get(t)) is not None:
                        open_grants.pop(Path(d['path']), None)
                        if not open_grants:
                            del self.verify_grants[t]
                case 'SEARCH_GRANT':
                    self.search_grants.setdefault(t, []).append((Path(d['path']), d['change']))
                case 'COMMIT_INTENT':
                    self.intents[t] = list(d['operations'])
                    self.owed[t] = tuple(_read_owed(o) for o in d['owed']) if 'owed' in d else None
                case 'OP_DONE':
                    self.done.setdefault(t, set()).add(d['index'])
                    if 'acl_failed' in d:
                        self.acl_failed.setdefault(t, {})[d['index']] = list(d['acl_failed'])
                    if 'acl_after' in d and t in self.intents:
                        op = self.intents[t][d['index']].copy()
                        op['acl_after'] = dict(d['acl_after'])
                        for key in ('acl_entries', 'acl_digest'):
                            if key in d:
                                op[key] = d[key]
                        self.intents[t][d['index']] = op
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
                    if d.get('refused'):
                        # The publication outcome of an ``empty`` DELETE: os.rmdir refused, nothing
                        # was removed and no record was kept (txn.forward_rmdir).
                        self.intents[t][d['index']] = dict(self.intents[t][d['index']], refused=True)
                case 'OP_PARENTS':
                    # Identities of the parents an operation installs, journaled before they appear;
                    # a replay that rebuilds them records again and the newest record wins.
                    op = self.intents[t][d['index']].copy()
                    op['directory_ids'] = d['directory_ids']
                    self.intents[t][d['index']] = op
                case 'UNDO_PARENTS':
                    # Ancestors the undo itself recreated before a restore renamed into them (newest wins).
                    self.undo_parents.setdefault(t, {})[d['index']] = d['directory_ids']
                case 'TXN_COMMITTED':
                    for op in self.intents.get(t, ()):
                        if op['kind'] == 'EXTERNAL':
                            op['image'] = d['external_written'][op['path']]
                    self.active.append(t)
                    self.pending = None
                    for directory in d.get('sealed_directories', ()):
                        parent = Path(directory)
                        self.written = {p: v for p, v in self.written.items()
                                        if not Path(p).is_relative_to(parent)}
                    self.written.update(d['written'])
                    self.recorded[t] = d['written']
                case 'TXN_ROLLED_BACK':
                    self.pending = None
                case 'BACKUP_PRUNED':
                    self.pruned.add(d['backup'])
                case 'UNDO_INTENT':
                    self.rollback_check = None
                    self.undo = (t, d)
                case 'ROLLBACK_CHECK':
                    self.rollback_check = t, {Path(p): change for p, change in d['rollback_seals'].items()}
                case 'ROLLBACK_CHECK_DONE':
                    self.rollback_check = None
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
        """Return committed operations in chronological order since the last baseline reset. A
        refused rmdir changed nothing: it neither covers nor prunes any pre-image, so it is none."""
        return [op for t in self.active for op in self.intents[t] if not op.get('refused')]

    def written_inodes(self) -> dict[tuple[int, int], Image]:
        """The verified content images the baseline wrote, by the inode identity journaled with each
        write; a later MOVE or mode-only chmod keeps them (EG2-04-COMPOSE)."""
        return transaction.written_identities(self.baseline_ops())

    def commits(self) -> list[transaction.Commit]:
        """The baseline's commits, oldest first, to follow a live path back to the content its undo
        would replace, whatever inode holds it now (EG2-04-COMPOSE-REPLACE)."""
        return [([op for op in self.intents[t] if not op.get('refused')], self.recorded[t])
                for t in self.active]


def mode_targets(ops: Sequence[Operation], *, seals_only: bool = False) -> dict[Path, ModeChange]:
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
            if not seals_only or op.get('seal'):
                targets[p] = op['change']
            else:
                targets.pop(p, None)
    return targets


def acl_snapshot(op: Operation) -> dict[str, list]:
    """The prior DACLs of an ACL operation's retained snapshot; a damaged one raises."""
    backup = Path(op['backup'])
    try:
        prior = json.loads(backup.read_text(encoding='utf-8'))['entries']
        if not isinstance(prior, dict):
            raise TypeError('entries')
    except (ValueError, KeyError, TypeError) as exc:
        raise UpgradeError(f'damaged ACL snapshot: {backup}') from exc
    return prior


def require_acl_snapshots(ops: Sequence[Operation]) -> None:
    """HI-02: an acknowledged ACL operation always retains its snapshot (it is written before the
    first DACL write and never pruned). Without it the grant cannot be undone, so the undo is
    refused before its intent instead of reporting success with the grant left in place. Only an
    unacknowledged operation may lack it: that grant never started.

    A readable snapshot is not proof that every acknowledged pre-image is still in it: it is
    validated against the operation's OP_DONE, which journals the snapshot's keys and the SHA-256
    of its bytes (older journals: the keys of ``acl_after``). A missing entry or a changed snapshot
    is refused the same way, also with ``--force``: no undo may restore some DACLs and report
    success while a lost pre-image leaves a grant in place. A new undo runs this before its intent;
    ``finish_undo`` runs it again on every undo, including one resumed by recovery, before its
    first inverse (HI-02, fourth review)."""
    for op in ops:
        if op['kind'] != 'ACL':
            continue
        backup = Path(op['backup'])
        if not present(backup):
            # Not a ChangedPathError: --force cannot supply the lost pre-image.
            raise UpgradeError(f'missing ACL snapshot, the grant cannot be undone: {op["path"]}')
        prior = acl_snapshot(op)
        recorded = op.get('acl_entries', op.get('acl_after'))
        if recorded is not None and (lost := sorted(set(recorded) - set(prior))):
            raise UpgradeError(f'incomplete ACL snapshot, the grant cannot be undone: {op["path"]} '
                               f'(no pre-image for {", ".join(lost[:3])})')
        if 'acl_digest' in op and acl_digest(backup) != op['acl_digest']:
            raise UpgradeError(f'ACL snapshot changed since the grant, it cannot be undone: {op["path"]}')


def acl_targets(ops: Sequence[Operation]) -> dict[Path, str]:
    """HI-02: the DACL each granted entry had after its (latest) grant. Renames carry entries along;
    a replaced or deleted entry is no longer the one granted (its own undo restores it)."""
    targets: dict[Path, str] = {}
    for op in ops:
        p = Path(op['path'])
        if op['kind'] == 'MOVE':
            dst = destination(op)
            targets = {dst / q.relative_to(p) if q.is_relative_to(p) else q: v
                       for q, v in targets.items()}
        elif op.get('inplace') or op.get('refused'):
            continue  # the inode and its DACL stay
        elif op['kind'] in ('DELETE', 'REPLACE', 'CREATE'):
            targets = {q: v for q, v in targets.items() if not q.is_relative_to(p)}
        elif op['kind'] == 'ACL':
            prior = acl_snapshot(op)
            after = op.get('acl_after', {})
            for rel in prior:
                # No recorded post-state (unreadable after the grant): never overwrite unverified.
                targets[acl_entry(p, rel)] = after.get(rel, '')
    return targets


def check_acls(ops: Sequence[Operation]) -> None:
    """Refuse an ordinary rollback when a granted entry's DACL changed since the upgrade, as a
    changed file is refused: restoring the snapshot would overwrite the later edit."""
    acl = None
    for entry, expected in acl_targets(ops).items():
        if not entry.exists(follow_symlinks=False) or entry.is_symlink():
            continue  # nothing the undo would write
        acl = acl or winacl.backend()
        try:
            current = acl.read(str(entry))
        except OSError as exc:
            raise ChangedPathError(f'access list cannot be verified: {entry}') from exc
        if current != expected:
            raise ChangedPathError(f'access list changed since upgrade: {entry}')


def identity_of(op: Operation) -> tuple[int, int] | None:
    """The journaled ``identity`` of an operation (an in-place REPLACE: the inode it writes; a kept
    MOVE: the inode it renames). An in-place write journaled before identities: the live path."""
    if 'identity' in op:
        return op['identity'][0], op['identity'][1]
    return inode(Path(op['path'])) if op['kind'] == 'REPLACE' and op.get('inplace') else None


def moved_inode(op: Operation) -> tuple[int, int] | None:
    """The baseline regular file or directory a kept MOVE renamed; None for a link or an old journal."""
    return identity_of(op) if op['kind'] == 'MOVE' else None


def inplace_covered(op: Operation, cover: Operation | None, needed: set[tuple[int, int]]) -> bool:
    """An in-place pre-image is superseded by INODE, never by a byte copy (DP9d): when an earlier
    in-place write of the same inode retains the first image (a MOVE undo in between writes its kept
    bytes back into the renamed-back inode, ``reconcile``), or when the entry at its path is one an
    earlier write, removal or creation restores by its own undo. A MOVE's kept copy holds bytes, not
    the inode; an in-place write of another inode at that path retains nothing for this one."""
    identity = identity_of(op)
    if identity is not None and identity in needed:
        return True
    if cover is None or cover['kind'] == 'MOVE':
        return False
    return not (cover['kind'] == 'REPLACE' and cover.get('inplace') and identity_of(cover) != identity)


def maintain(installation: Installation, journal: Journal) -> None:
    """Replay post-commit housekeeping: retain only first pre-images, then discard disposable stages.

    A backup that holds a name of an inode an older in-place write still has to be undone into is
    kept although its path is covered (DP9a): undo renames it back before that in-place inverse writes
    the saved bytes into the inode, so every name of the original inode is restored. An in-place
    pre-image itself is pruned by inode identity only (``inplace_covered``, DP9d)."""
    h = History(journal)
    previous: list[Operation] = []
    external_paths = set()
    needed: set[tuple[int, int]] = set()  # identities of in-place writes whose undo is retained
    for op in h.baseline_ops():
        cover = covering(Path(op['path']), previous)
        if op['kind'] == 'REPLACE' and op.get('inplace'):
            prune = op['backup'] in h.pruned or inplace_covered(op, cover, needed)
        else:
            # An edit below a kept MOVE keeps its own pre-image: the undo renames the entry itself
            # back and does not rely on the copy (L-1).
            cover = covering(Path(op['path']), previous, move_copy_covers=False)
            backup = Path(op['backup'])
            prune = ((op['kind'] in ('DELETE', 'REPLACE') and cover is not None and not backup.is_symlink()
                      and (op['backup'] in h.pruned or not holds(backup, needed)))
                     or (op['kind'] == 'EXTERNAL' and op['path'] in external_paths
                         and op['before'] is not None))
        if prune:
            if op['backup'] not in h.pruned:
                journal.append('baseline', 'BACKUP_PRUNED', {'backup': op['backup']})
            remove_private_tree(Path(op['backup']))
        elif op['kind'] == 'REPLACE' and op.get('inplace') and (identity := identity_of(op)) is not None:
            needed.add(identity)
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
                remove_private_tree(base)


class UndoParents:
    """Directories the running undo recreated itself (journaled UNDO_PARENTS), per plan index.

    A restore renames an entry back below a parent that a later operation of the pair removed. That
    parent is rebuilt like a forward parent (identities journaled, exclusive publication), so an
    older operation that installed the parent at that name can remove it by identity as well.
    """

    def __init__(self, journal: Journal, uid: str, recorded: dict[int, dict[str, list[int]]]) -> None:
        self.journal, self.uid = journal, uid
        self.recorded = {index: dict(ids) for index, ids in recorded.items()}

    def prepare(self, index: int, op: Operation, target: Path) -> None:
        """Recreate the missing ancestors of ``target`` before an entry is renamed there."""
        missing = []
        directory = target.parent
        while not os.path.lexists(directory) and directory != directory.parent:
            missing.append(str(directory))  # deepest first
            directory = directory.parent

        def record(identities: dict[str, list[int]]) -> None:
            self.journal.append(self.uid, 'UNDO_PARENTS', {'index': index, 'directory_ids': identities})
            self.recorded[index] = identities

        ownership.restore_parents(missing, transaction.parent_scratch(op), record, self.recorded.get(index))

    def recreated(self, directory: Path) -> bool:
        return any(_installed(directory, ids.get(str(directory))) for ids in self.recorded.values())


def _nonempty(path: Path, grant: StampGrants) -> bool:
    """List a created directory under its current mode, which may lack owner read (StampGrants)."""
    with grant(path, path.lstat()):
        return any(path.iterdir())


def restore_inplace(path: Path, backup: Path, stage: Path) -> None:
    """Undo a ``write_in_place``: write the saved bytes back into the SAME inode (every hard link sees
    them again) and restore its mode, then consume the backup. Idempotent. Where the inode is gone (a
    later replacement whose own backup was pruned) or a stranger stands there (forced undo), the
    file is recreated from the backup instead."""
    if present(path) and (path.is_symlink() or not path.is_file()):
        remove_tree(stage)
        replace(path, stage)
    if present(path):
        rewrite(path, backup)
    else:
        copy_file(backup, path)
    remove_tree(backup)


def rewrite(path: Path, source: Path) -> None:
    """Write ``source``'s bytes and mode into the existing inode at ``path``."""
    mode = stat.S_IMODE(source.stat().st_mode)
    current = stat.S_IMODE(path.stat().st_mode)
    if os.name != 'nt' and not current & stat.S_IWUSR:
        chmod_durable(path, current | stat.S_IWUSR)  # a later mode change: the mode is restored below
    write_into(path, source)
    if os.name != 'nt' and stat.S_IMODE(path.stat().st_mode) != mode:
        chmod_durable(path, mode)


def reconcile(live: Path, copy: Path, *, proven: bool = True) -> None:
    """Make the entry at ``live`` (a MOVE's own inode, renamed back) equal its kept copy WITHOUT
    replacing an inode that is still there (DP9d): differing bytes are written into the same inode,
    an entry that no longer exists comes from the copy, one the copy lacks (forced undo) is removed.
    Idempotent (the copy is never changed); modes and times are restored after the entries.
    ``proven``: ``live`` is known to be the original inode. The journal has no identity for an entry
    below a moved directory, so a differing one with other names is replaced, never written into: the
    other names may belong to an unrelated file (DP9h)."""
    if copy.is_symlink():
        if not live.is_symlink() or os.readlink(live) != os.readlink(copy):  # noqa: PTH115
            discard_tree(live)
            save_move(copy, live)
        return
    info = copy.stat()
    mode = stat.S_IMODE(info.st_mode)
    if copy.is_dir():
        if live.is_symlink() or live.is_junction() or not live.is_dir():
            discard_tree(live)
            save_move(copy, live)
            return
        current = stat.S_IMODE(live.stat().st_mode)
        if os.name != 'nt' and current & 0o700 != 0o700:
            chmod_durable(live, current | 0o700)
        names = {e.name for e in os.scandir(copy)}
        for extra in sorted({e.name for e in os.scandir(live)} - names):
            discard_tree(live / extra)
        for name in sorted(names):
            reconcile(live / name, copy / name, proven=False)
        fsync_dir(live)
    elif live.is_symlink() or not live.is_file():
        discard_tree(live)
        save_move(copy, live)
        return
    elif stamp(live) != stamp(copy):
        if not proven and live.stat().st_nlink > 1:
            discard_tree(live)
            save_move(copy, live)
            return
        rewrite(live, copy)
    if os.name != 'nt' and stat.S_IMODE(live.stat().st_mode) != mode:
        chmod_durable(live, mode)
    os.utime(live, ns=(info.st_atime_ns, info.st_mtime_ns))


def recreate_rmdir(path: Path, backup: Path, stage: Path) -> None:
    """Undo an ``empty`` DELETE from its record (txn.forward_rmdir): recreate the directory with the
    metadata ``dirmeta.capture`` recorded (mode, times, owner and group, extended attributes, Windows
    DACL and attributes). A directory still present (crash before the rmdir, or recreated by an
    interrupted undo) is kept and only gets the recorded metadata. Idempotent."""
    record = json.loads(backup.read_text(encoding='utf-8'))
    if present(path) and (path.is_symlink() or path.is_junction() or not path.is_dir()):
        remove_tree(stage)  # forced undo over a stranger: keep it aside, as the DELETE inverse does
        replace(path, stage)
    if not present(path):
        path.mkdir(mode=0o700)
        fsync_dir(path.parent)
    # Always (re)apply: a recreated directory may even reuse the original inode number.
    dirmeta.restore(path, record)
    fsync_dir(path.parent)
    remove_tree(backup)


def inverse(op: Operation, grant: StampGrants, prepare: Callable[[Path], None] = lambda target: None,
            recreated: Callable[[Path], bool] = lambda directory: False) -> None:
    """Idempotently undo an applied or half-applied operation; consume retained pre-images last.

    ``prepare`` recreates the missing ancestors of a path before an entry is renamed back there;
    ``recreated`` tells whether a directory is one the running undo recreated that way.

    Fingerprints and listings work under the modes found: an owned directory without owner read is
    listed under a journaled temporary grant, released before the entry is moved.
    """
    path, backup, stage = Path(op['path']), Path(op['backup']), Path(op['stage'])
    kind = op['kind']
    targets = [path, destination(op)] if kind == 'MOVE' else [path]
    for target in targets:
        if target.parent.resolve() != target.parent:
            raise ChangedPathError(f'restore refused through redirected parent: {target.parent}')
    if kind == 'ACL':
        # Owner ruling D4: restore each snapshotted DACL, children first. No snapshot means the
        # grant never started (the snapshot precedes every DACL write) - but only for an
        # unacknowledged operation; an acknowledged one without its snapshot cannot be undone
        # (HI-02) and is refused rather than reported as rolled back.
        # Keys are relative to the (rebound) target, so this also holds after a move. An entry
        # whose DACL cannot be read now is restored anyway; only a failed restore raises.
        if not present(backup) and op.get('applied'):
            raise UpgradeError(f'missing ACL snapshot, the grant cannot be undone: {path}')
        if present(backup):
            acl = winacl.backend()
            prior = acl_snapshot(op)
            for rel in sorted(prior, key=lambda e: (-len(PurePosixPath(e).parts), e)):
                entry = acl_entry(path, rel)
                if not entry.exists(follow_symlinks=False) or entry.is_symlink():
                    continue
                try:
                    unchanged = acl.read(str(entry)) == prior[rel][0]
                except OSError:
                    unchanged = False
                if not unchanged:
                    acl.write(str(entry), prior[rel][0])
        return
    if kind == 'CHMOD':
        # A pruned replacement can leave no intermediate inode to chmod. The older
        # REPLACE/MOVE will restore the retained original, with its own permissions.
        if 'change' not in op:
            raise UpgradeError(f'missing chmod metadata: {path}')
        if present(path):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ChangedPathError(f'unsafe chmod target: {path}')
            change = op['change']
            if change['directory'] and not check_mode(path, change, identity_only=True):
                raise ChangedPathError(f'changed chmod target: {path}')
            chmod_durable(path, change['before'])
        return
    private_directory(backup.parent, create=False)
    private_directory(stage.parent)
    if kind == 'MOVE':
        _inverse_move(op, path, destination(op), backup, force=bool(op.get('force')), prepare=prepare,
                      grant=grant)
    elif kind == 'REPLACE' and op.get('inplace'):
        if present(backup):  # absent: never written (the backup precedes the write), or pruned
            if not present(path):
                prepare(path)
            restore_inplace(path, backup, stage)
    elif kind == 'DELETE' and op.get('empty') and not backup.is_dir():
        if present(backup):
            if not present(path):
                prepare(path)
            recreate_rmdir(path, backup, stage)
    elif kind in ('REPLACE', 'DELETE') and present(backup):
        if present(path):
            remove_private_tree(stage)
            replace(path, stage)
        prepare(path)
        replace(backup, path)
    elif (kind == 'CREATE' or op.get('pruned')) and present(path) and not present(stage):
        if op.get('image', {}).get('kind') == 'dir' and _nonempty(path, grant):
            raise ChangedPathError(f'unexpected entries in created directory: {path}')
        replace(path, stage)
    for name in op['parents']:
        directory = Path(name)
        # Only parents this operation installed are removed (also under --force), decided by
        # identity, never by name: the newest OP_PARENTS record names the levels its rename
        # published, and the directory there must still be that very directory, or one this
        # undo recreated at that name for a restore (a later operation of the pair had removed
        # it). Another process's directory keeps its inode, mode and contents.
        if 'directory_ids' in op and (name not in op['directory_ids'] or not (
                _installed(directory, op['directory_ids'][name]) or recreated(directory))):
            continue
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


def _installed(directory: Path, identity: list[int] | None) -> bool:
    """Whether ``directory`` is still the very directory whose identity the journal recorded."""
    if identity is None:
        return False
    try:
        info = directory.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISDIR(info.st_mode) and [info.st_dev, info.st_ino] == list(identity)


def _same(a: Path, b: Path, grant: StampGrants) -> bool:
    """An entry that cannot be imaged is simply different; comparing never fails the undo."""
    try:
        return stamp(a, grant=grant) == stamp(b, grant=grant)
    except (OSError, UpgradeError):
        return False


def _inverse_move(op: Operation, path: Path, dst: Path, backup: Path, *, force: bool,
                  prepare: Callable[[Path], None], grant: StampGrants) -> None:
    """Rename the original back whenever it exists (L-1); the retained copy is only a fallback.

    Inverses run newest first, so every later edit under the destination has already been
    undone from its own retained pre-image; any remaining difference came from another
    process. Only --force discards such changes: the copy's content is then written into the
    renamed-back inode, so every hard link sees it (DP9d, ``reconcile``), or installed in its
    place where the journaled inode is gone.
    """
    moved = moved_inode(op)

    def restore_copy() -> None:
        if not (force and present(backup)) or _same(path, backup, grant):
            return
        if moved is not None and entry_id(path) == moved:
            reconcile(path, backup)
        else:
            discard_tree(path)
            replace(backup, path)

    if present(dst) and not present(path):
        prepare(path)
        replace(dst, path)
        restore_copy()
    elif present(path) and not present(dst):
        # The rename did not happen, or the inverse rename already put the original back.
        restore_copy()
    elif present(path) and present(dst):
        if not force:
            raise ChangedPathError(f'both ends of a MOVE exist: {path} and {dst}; '
                                   'move the one created later out of the way')
        discard_tree(path)
        replace(dst, path)
        restore_copy()
    elif present(backup):
        # The original is gone (removed by another process): the copy is the only baseline.
        prepare(path)
        replace(backup, path)


def finish_undo(journal: Journal, h: History) -> tuple[str, ...]:
    """Resume the recorded undo, acknowledging individual operations before sealing it."""
    if h.undo is None:
        raise UpgradeError('missing undo intent')
    uid, plan = h.undo
    # HI-02: every undo path, also one resumed from its intent after a crash, validates the
    # retained ACL snapshots of the acknowledged operations it has still to undo (journaled keys
    # and digest) before it restores anything. A snapshot that lost or changed a pre-image since
    # the intent refuses here, before any inverse and without UNDO_DONE, so the undo stays pending
    # instead of being sealed with a grant left in place. Plans written before the ``applied``
    # flag treat every baseline operation as acknowledged.
    require_acl_snapshots([op for i, op in enumerate(plan['operations'])
                           if i not in h.done.get(uid, ())
                           and op.get('applied', plan['partial'] is None)])
    skipped = [*plan.get('skipped_externals', ()), *h.skipped.get(uid, ())]
    grant = StampGrants(journal, uid)
    parents = UndoParents(journal, uid, h.undo_parents.get(uid, {}))
    for i, op in enumerate(plan['operations']):
        if i in h.done.get(uid, ()):
            continue
        done: dict = {'index': i}
        if op['kind'] == 'EXTERNAL':
            if not op.get('skip_external') and not inverse_external(op, baseline=plan['partial'] is None):
                skipped.append(op['path'])
                done['skipped_external'] = op['path']
        else:
            inverse(op, grant, lambda target, i=i, op=op: parents.prepare(i, op, target), parents.recreated)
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
    # Acknowledged operations: every baseline operation, and those of a partial transaction whose
    # OP_DONE is journaled. Only they must have their retained pre-image (HI-02).
    acknowledged = h.done.get(partial, set()) if partial is not None else None
    for index in reversed(range(len(ops))):
        op = ops[index]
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
        undo.update(pruned=op['backup'] in h.pruned, force=force,
                    applied=acknowledged is None or index in acknowledged)
        if acknowledged is not None and index not in acknowledged:
            undo['tentative'] = True  # possibly half-applied (informational; parents go by identity)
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
    for uid, grants in h.verify_grants.items():
        # Interrupted while comparing a file under a temporary owner-read grant (EG2-04).
        revert_read_grants(grants.items())
        for path in grants:
            journal.append(uid, 'READ_GRANT_RESTORED', {'path': str(path)})
    if h.rollback_check:
        uid, seals = h.rollback_check
        close_seals(seals)
        journal.append(uid, 'ROLLBACK_CHECK_DONE', {})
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
            # Before the intent only journaled owner-read and owner-search grants changed a live
            # original; a read grant can lie below a directory given owner search.
            revert_read_grants(h.read_grants.get(txn, ()))
            revert_search_grants(h.search_grants.get(txn, ()))
            journal.append(txn, 'TXN_ROLLED_BACK', {})
        elif rollback:
            # Only the first unacknowledged operation can be half-applied; every read or search
            # grant was applied before the intent, so it is undone even when not yet acknowledged.
            n = len(h.done.get(txn, ()))
            require_acl_snapshots([op for i, op in enumerate(h.intents[txn][:n + 1])
                                   if i in h.done.get(txn, ())])
            ops = [op for i, op in enumerate(h.intents[txn])
                   if i <= n or op.get('read_grant') or op.get('search_grant')]
            start_undo(journal, ops, txn, source, target)
        else:
            complete(journal, txn, h.intents[txn], h.done.get(txn, ()), h.written, carried=h.written_inodes(),
                     commits=h.commits())
            outcome = 'completed'
        owed = h.owed[txn] if outcome == 'completed' else ()
        if outcome == 'completed' and (failed := History(journal).acl_failed.get(txn)):
            owed = (*(owed or ()), *acl_owed(f'{source}__{target}', h.intents[txn], failed))
        result = source, target, outcome, owed, ()
    maintain(installation, journal)
    return result


def journal_seals(journal: Journal) -> tuple[Path, ...]:
    """Directories the journal itself made unreadable and that still are exactly as it left them.

    The liveness store scan may skip them. A known record or lock path inside one stays
    inconclusive (R14a-3): the mode does not show that a descriptor opened before the seal
    is closed or unlocked.
    """
    h = History(journal)
    pending = h.intents.get(h.pending, []) if h.pending else []
    found = []
    for ops, unfinished in ((h.baseline_ops(), False), (pending, True)):
        for op in ops:
            change = op.get('change')
            if (op['kind'] != 'CHMOD' or op.get('grant') or not change or not change['directory']
                    or change['after'] & 0o500 == 0o500):
                continue
            path = Path(op['path'])
            try:
                if check_mode(path, change, pending=unfinished):
                    found.append(path)
            except PermissionError:
                continue  # inside an enclosing seal, which covers it
    return tuple(found)


def rollback_locked(journal: Journal, force: bool,
                    ready: Callable[[], None] | None = None) -> tuple[str, ...]:
    """Validate the committed tree before starting a single baseline-wide undo.

    ``ready`` runs last, while the journal-owned seals are open, so a caller can inspect them.
    """
    h = History(journal)
    if not h.active:
        return ()
    ops = h.baseline_ops()
    require_acl_snapshots(ops)
    if not force:
        check_acls(ops)
        for path, image in h.written.items():
            if (image or {}).get('kind') == 'opaque-dir':
                raise ChangedPathError(f'legacy sealed directory has no verified subtree image: {path}; '
                                       'back up any later changes before using rollback --force')
    seals = mode_targets(ops, seals_only=True) if not force else {}
    uid = uuid4().hex
    checking = False

    def check_begins() -> None:
        # Durable before the first seal is opened or the first owner-read grant is made, so an
        # interrupted check is finished by recovery (close_seals, revert of the grants).
        nonlocal checking
        if not checking:
            journal.append(uid, 'ROLLBACK_CHECK', {'rollback_seals': {str(p): v for p, v in seals.items()}})
            checking = True

    if seals:
        visible = [p for p in seals if not any(parent in seals for parent in p.parents)]
        for path in visible:
            if not check_mode(path, seals[path]):
                raise ChangedPathError(f'path changed since upgrade: {path}')
        check_begins()
    try:
        if not force:
            open_seals(seals, committed=True)
            projected = {p: change['after'] for p, change in seals.items()}
            # An owned directory without owner read is listed under a journaled temporary grant
            # (StampGrants), released before the undo starts.
            grant = StampGrants(journal, 'baseline')
            for path, change in mode_targets(ops).items():
                if path not in seals and not check_mode(path, change):
                    raise ChangedPathError(f'path changed since upgrade: {path}')
            # A file the tool wrote without owner read is compared by content under a
            # journaled temporary grant, never accepted from its size marker (EG2-04); also
            # when a later pair moved it or changed only its mode (by inode, EG2-04-COMPOSE), and
            # when undo would discard a file another process put at a written path (by path through
            # the commits, EG2-04-COMPOSE-REPLACE).
            read = ContentGrants(journal, uid, check_begins).reader(
                h.written, h.written_inodes(), commits=h.commits(), verify_carried=True)
            for p, expected in h.written.items():
                if not matches(Path(p), expected, projected=projected, unreadable=read, grant=grant):
                    raise ChangedPathError(f'path changed or unverifiable since upgrade: {p}')
    except (OSError, UpgradeError) as exc:
        if checking:
            close_seals(seals)
            journal.append(uid, 'ROLLBACK_CHECK_DONE', {})
        raise ChangedPathError(str(exc)) from exc
    if ready is not None:
        try:
            ready()
        except BaseException:
            if checking:
                close_seals(seals)
                journal.append(uid, 'ROLLBACK_CHECK_DONE', {})
            raise
    return start_undo(journal, ops, None, h.begin[h.active[0]]['source'],
                      h.begin[h.active[-1]]['target'], force=force)
