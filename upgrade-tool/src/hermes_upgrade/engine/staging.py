"""Ordered virtual filesystem edits. No migration writes an original."""

import hashlib
import os
import sqlite3
import stat
from collections.abc import Iterable, Sequence
from contextlib import closing
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from hermes_upgrade.engine.api import EntryInfo, ReadOnlyViewError, UpgradeError, VerificationError
from hermes_upgrade.engine.home import SIDECARS, Home, Installation, sidecar_size
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.lib.fsx import (
    chmod_durable,
    copy_file,
    create_private_file,
    existing_parent,
    private_directory,
    same_filesystem,
    sha256_file,
)

type Kind = Literal['REPLACE', 'CREATE', 'MOVE', 'DELETE', 'CHMOD', 'EXTERNAL']


class Image(TypedDict):
    size: int
    sha256: str
    kind: NotRequired[str]
    mode: NotRequired[int]


class ModeChange(TypedDict):
    before: int
    after: int
    dev: int | None
    ino: int | None
    directory: bool


class Operation(TypedDict):
    """Bound rename plan. keep_move saves a baseline copy in case the destination is edited;
    pruned marks a superseded backup that inverse must not attempt to restore.
    """

    kind: Kind
    path: str
    home: str
    rel: str
    base: str
    stage: str
    backup: str
    parents: list[str]
    dst: NotRequired[str]
    image: NotRequired[Image]
    keep_move: NotRequired[bool]
    pruned: NotRequired[bool]
    force: NotRequired[bool]
    change: NotRequired[ModeChange]
    before: NotRequired[Image | None]
    file_mode: NotRequired[int | None]
    temporary: NotRequired[str]
    skip_external: NotRequired[bool]
    directory_ids: NotRequired[dict[str, list[int]]]
    read_grant: NotRequired[bool]
    sync_grant: NotRequired[Literal['open', 'close']]


def destination(op: Operation) -> Path:
    """Return the MOVE target; reject an incomplete plan rather than guessing a destination."""
    if 'dst' not in op:
        raise UpgradeError('MOVE has no destination')
    return Path(op['dst'])


def origin(p: Path, ops: Sequence[Operation]) -> Path | None:
    """Trace moves back to a baseline identity; None means the pre-image is already covered."""
    for op in reversed(ops):
        if op['kind'] == 'CHMOD':  # Metadata alone cannot supply a content pre-image.
            continue
        a = Path(op['path'])
        if op['kind'] == 'MOVE' and p.is_relative_to(b := destination(op)):
            if op.get('keep_move'):
                return None
            p = a / p.relative_to(b)
        elif p.is_relative_to(a) or str(p) in op['parents']:
            return None
    return p


def _owned(st: os.stat_result) -> bool:
    """Only the owner (or a privileged user, who needs no grant) may change a mode."""
    return st.st_uid == os.geteuid()


def revert_read_grants(grants: Iterable[tuple[Path, ModeChange]]) -> None:
    """Restore originals that a transaction without COMMIT_INTENT gave owner read (Overlay.grant_read).

    Newest first; only the identified inode, and only while it still has the granted mode
    (otherwise the grant never took effect or something else changed it since; left as is).
    """
    for path, change in reversed(list(grants)):
        if path.parent.resolve() != path.parent:
            continue
        try:
            st = path.lstat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        if (stat.S_ISREG(st.st_mode) and (st.st_dev, st.st_ino) == (change['dev'], change['ino'])
                and stat.S_IMODE(st.st_mode) == change['after']):
            chmod_durable(path, change['before'])


def transform(raw: bytes, encoding: str, newline: str) -> bytes:
    if encoding not in ('utf-8', 'utf-8-sig') or newline not in ('\n', '\r\n'):
        raise ValueError('unsupported text transfer')
    return raw.decode(encoding).replace('\r\n', '\n').replace('\r', '\n').replace('\n', newline).encode()


class Overlay:
    def __init__(self, installation: Installation, journal: Journal, txn: str) -> None:
        self.work = installation.root / '.upgrade'
        self.homes = {home.id: home for home in installation.homes}
        self.journal = journal
        self.txn = txn
        self.withheld: tuple[Path, ...] = ()
        self.ops: list[Operation] = []
        self.next_slot = 0
        self.stage_modes: dict[Path, tuple[Home, ModeChange]] = {}
        self.modes: dict[Path, tuple[Home, ModeChange]] = {}
        self.chmod_stages: set[Path] = set()
        # Originals given owner read before COMMIT_INTENT (grant_read): physical -> (logical, home, change).
        self.read_grants: dict[Path, tuple[Path, Home, ModeChange]] = {}
        # Physical pre-images, including files reached through an earlier overlay MOVE.
        self.stages: dict[Path, Path | None] = {}
        self.preimages: dict[Path, tuple[str, int]] = {}
        self.sidecar_deletes: dict[Path, list[Operation]] = {}
        self.directories: set[Path] = set()
        self.verbatim: set[Path] = set()
        self.text_copies: dict[Path, tuple[Path, bytes, str, str]] = {}
        self.replacements: dict[Path, Path] = {}
        self.stores: set[Path] = set()
        self.connections: dict[Path, sqlite3.Connection] = {}
        self.stage_readers: dict[Path, list[sqlite3.Connection]] = {}

    def mode(self, p: Path, default: int) -> int:
        if p in self.modes:
            return self.modes[p][1]['after']
        physical = self.lookup(p)
        if physical in self.read_grants:
            # A read grant is not a change of the step: without a pending chmod, the original mode.
            return self.read_grants[physical][2]['before']
        return default

    def chmod(self, p: Path, home: Home, mode: int, entry: EntryInfo) -> None:
        physical = self.lookup(p)
        if physical in self.stages:
            assert physical is not None
            physical.chmod(mode)
            self.chmod_stages.add(physical)
            return
        assert entry.mode is not None
        if p not in self.modes:
            self.modes[p] = home, ModeChange(before=entry.mode, after=mode, dev=entry.dev,
                                             ino=entry.ino, directory=entry.kind == 'dir')
        change = self.modes[p][1]
        change['after'] = mode
        if change['before'] == mode:
            del self.modes[p]

    def seal_modes(self) -> None:
        # Structural edits have settled. Tighten parents last; undo opens them first.
        for p in sorted(self.modes, key=lambda p: len(p.parts), reverse=True):
            home, change = self.modes[p]
            op = self._op('CHMOD', p, home)
            op['change'] = change
            self.ops.append(op)
        self.ops[:0] = self._read_grant_ops()
        self.ops[:0] = self._sync_grant_ops()

    def grant_read(self, physical: Path, logical: Path, home: Home) -> None:
        """Apply the release's owner-read repair to an original before the first read of it.

        The release adds owner read and write to its store family and then reads it
        (v0.23.2:hermes_state.py:291-315,834-842; v2026.8.13:hermes_state.py:1763-1805). A
        pending chmod that gives owner read to an owned regular original without it does the
        same here, inside the transaction: a ``READ_GRANT`` record (path, identity, mode before
        and after) is durable before the live original changes, then only the owner read/write
        bits of the pending chmod are added. The intent carries the grant ahead of every other
        file operation (``seal_modes``); a transaction without COMMIT_INTENT restores the mode
        (``txn.revert_read_grants``), and so does every undo. A read the release could not make
        either (no pending grant, another owner, a different inode, a read-only filesystem) is
        left to fail as the opener would; it is never treated as readable.
        """
        if (os.name == 'nt' or physical in self.read_grants or physical in self.stages
                or physical.is_relative_to(self.work)):
            return
        pending = self.modes.get(logical)
        if pending is None or os.access(physical, os.R_OK):
            return
        try:
            st = physical.lstat()
        except FileNotFoundError:
            return
        change = pending[1]
        if (not stat.S_ISREG(st.st_mode) or change['directory'] or st.st_uid != os.geteuid()
                or change['dev'] not in (None, st.st_dev) or change['ino'] not in (None, st.st_ino)
                or not change['after'] & stat.S_IRUSR or os.statvfs(physical).f_flag & os.ST_RDONLY):
            return
        before = stat.S_IMODE(st.st_mode)
        grant = ModeChange(before=before, after=before | (change['after'] & (stat.S_IRUSR | stat.S_IWUSR)),
                           dev=st.st_dev, ino=st.st_ino, directory=False)
        self.journal.append(self.txn, 'READ_GRANT', {'path': str(physical), 'change': grant})
        self.read_grants[physical] = logical, home, grant
        chmod_durable(physical, grant['after'])

    def grant_family_read(self, logical: Path, home: Home) -> None:
        """grant_read for a store main and every recovery sidecar a reader or stage would copy."""
        for suffix in ('', *SIDECARS):
            member = Path(f'{logical}{suffix}')
            physical = self.lookup(member)
            if physical is not None:
                self.grant_read(physical, member, home)

    def release_home(self, home: Home) -> None:
        """Undo the repairs staged for a home that a hold withholds: pending modes and read grants.

        A held home is left byte-identical. A grant's journal record stays; recovery reverts only
        an inode that still has the granted mode, so a grant reverted here is never applied twice.
        """
        for physical, (_, owner, grant) in list(self.read_grants.items()):
            if owner == home:
                revert_read_grants(((physical, grant),))
                del self.read_grants[physical]
        self.modes = {p: v for p, v in self.modes.items() if v[0] != home}

    def _read_grant_ops(self) -> list[Operation]:
        """Carry each pre-intent read grant into the intent and settle the live original's mode.

        The grant operation comes first, so forward replay finds it applied and every undo
        restores the original mode after the original itself is back. An original that stays
        live gets its final mode from the pending chmod (which now starts from the granted
        mode) or, when no chmod remains, from an operation that restores the original mode.
        """
        front = []
        for physical, (_, home, grant) in self.read_grants.items():
            op = self._op('CHMOD', physical, home)
            op['change'] = grant
            op['read_grant'] = True
            front.append(op)
            final: Path | None = physical
            for later in self.ops:
                if (later['kind'] not in ('MOVE', 'REPLACE', 'DELETE')
                        or not final.is_relative_to(a := Path(later['path']))):
                    continue
                if later['kind'] != 'MOVE':
                    final = None  # replaced or deleted: the backup keeps the granted inode
                    break
                final = destination(later) / final.relative_to(a)
            if final is None:
                continue
            settle = next((o for o in self.ops if o['kind'] == 'CHMOD' and Path(o['path']) == final), None)
            if settle is not None:
                settle['change'] = ModeChange(**{**settle['change'], 'before': grant['after']})
            else:
                settle = self._op('CHMOD', final, home)
                settle['change'] = ModeChange(**{**grant, 'before': grant['after'], 'after': grant['before']})
                self.ops.append(settle)
        return front

    def _sync_grant_ops(self) -> list[Operation]:
        """Owner read around the directory fsyncs of the commit renames (POSIX only).

        Every commit rename and unlink syncs the directory holding the entry (lib/fsx.py
        replace, remove_tree), and a POSIX directory can only be opened for that fsync with
        read permission. A directory the user owns but cannot read (e.g. 0300, which the
        release writes into) gets a journaled temporary owner-read grant: an opening CHMOD
        (``sync_grant='open'``) ahead of every other operation and a closing CHMOD back to the
        original mode after them, so the pair completes with the mode it found and every undo
        regrants read for the inverse renames before it restores the mode. A pending chmod of
        the same directory closes the grant itself. A directory that cannot be read nor
        granted (another owner) refuses the pair before the intent: never a skipped fsync.
        """
        if os.name == 'nt':
            return []
        directories: dict[Path, str] = {}
        for op in self.ops:
            if op['kind'] in ('CHMOD', 'EXTERNAL'):
                continue
            entries = (Path(op['path']), destination(op)) if op['kind'] == 'MOVE' else (Path(op['path']),)
            for entry in entries:
                directories.setdefault(existing_parent(entry.parent), op['home'])
        front = []
        for directory, home_id in directories.items():
            try:
                os.close(os.open(directory, os.O_RDONLY | os.O_DIRECTORY))
                continue
            except PermissionError:
                pass
            st = directory.lstat()
            if not stat.S_ISDIR(st.st_mode) or not _owned(st):
                raise UpgradeError(f'cannot sync directory without read permission: {directory}')
            if any(op['kind'] in ('MOVE', 'DELETE', 'REPLACE') and directory.is_relative_to(op['path'])
                   for op in self.ops):
                raise UpgradeError(f'cannot sync a directory the migration also moves: {directory}')
            home = self.homes[home_id]
            mode = stat.S_IMODE(st.st_mode)
            change = ModeChange(before=mode, after=mode | stat.S_IRUSR, dev=st.st_dev, ino=st.st_ino,
                                directory=True)
            op = self._op('CHMOD', directory, home)
            op['change'] = change
            op['sync_grant'] = 'open'
            front.append(op)
            pending = next((o for o in self.ops if o['kind'] == 'CHMOD' and Path(o['path']) == directory),
                           None)
            if pending is not None:
                pending['change'] = ModeChange(**{**pending['change'], 'before': change['after']})
                continue
            close = self._op('CHMOD', directory, home)
            close['change'] = ModeChange(**{**change, 'before': change['after'], 'after': mode})
            close['sync_grant'] = 'close'
            self.ops.append(close)
        return front

    def lookup(self, p: Path) -> Path | None:
        """Translate a virtual entry through pending renames, writes and tombstones."""
        for op in reversed(self.ops):
            a = Path(op['path'])
            if op['kind'] == 'MOVE' and p.is_relative_to(b := destination(op)):
                p = a / p.relative_to(b)
            elif p.is_relative_to(a):
                if op['kind'] in ('REPLACE', 'CREATE'):
                    return Path(op['stage']) / p.relative_to(a)
                return None
        return p

    def children(self, p: Path) -> set[str]:
        """Reconstruct immediate children through renames, including implicit parents."""
        edits = []
        for op in reversed(self.ops):
            a = Path(op['path'])
            if op['kind'] == 'MOVE':
                b = destination(op)
                if p.is_relative_to(b):
                    p = a / p.relative_to(b)
                    continue
                if b.is_relative_to(p):
                    edits.append((b.relative_to(p).parts[0], True))
            if p.is_relative_to(a):
                names = set()
                break
            if a.is_relative_to(p):
                rel = a.relative_to(p).parts
                if op['kind'] in ('REPLACE', 'CREATE'):
                    edits.append((rel[0], True))
                elif len(rel) == 1:
                    edits.append((rel[0], False))
        else:
            names = {q.name for q in p.iterdir()} if p.is_dir() else set()
        for name, add in reversed(edits):
            (names.add if add else names.discard)(name)
        return names

    def is_dir(self, p: Path) -> bool:
        """Test directories in the virtual tree, including newly created empty parents."""
        for op in reversed(self.ops):
            a = Path(op['path'])
            if str(p) in op['parents']:
                return True
            if op['kind'] == 'MOVE' and p.is_relative_to(b := destination(op)):
                p = a / p.relative_to(b)
            elif p.is_relative_to(a):
                return op['kind'] in ('CREATE', 'REPLACE') and (Path(op['stage']) / p.relative_to(a)).is_dir()
        return p.is_dir()

    def _exists(self, p: Path) -> bool:
        """Test the entry, not its target, for structural operations."""
        q = self.lookup(p)
        return bool((q and q.exists(follow_symlinks=False)) or self.is_dir(p))

    def _op(self, kind: Kind, p: Path, home: Home, dst: Path | None = None) -> Operation:
        """Allocate unique replay slots on the same filesystem as the real directory entry."""
        for held in self.withheld:
            for path in (p, dst):
                if path is not None and (path.is_relative_to(held)
                                         or (kind in ('DELETE', 'MOVE') and held.is_relative_to(path))):
                    raise ReadOnlyViewError(f'path overlaps held home: {path}')
        base = self.work / f'txn-{self.txn}'
        device_path = p.parent if p.is_symlink() else p
        if kind != 'CHMOD' and (not p.is_relative_to(self.work.parent)
                                or not same_filesystem(self.work, device_path)):
            if not same_filesystem(device_path, p.parent):
                raise UpgradeError(f'cannot rename a mount point: {p}')
            base = existing_parent(p.parent) / f'.hermes-upgrade-{self.txn}'
        label = 'root' if home.profile is None else 'profile-' + home.profile
        rel = p.relative_to(home.path) if p.is_relative_to(home.path) else Path(p.name)
        slot = Path(label) / str(self.next_slot) / rel
        self.next_slot += 1
        op = Operation(kind=kind, path=str(p), home=home.id, rel=rel.as_posix(), base=str(base),
                       stage=str(base / 'stage' / slot), backup=str(base / 'backup' / slot), parents=[])
        for slot_name in ('stage', 'backup'):
            private_directory(Path(op[slot_name]).parent, create=False)
        if dst is not None:
            op['dst'] = str(dst)
        if kind in ('CREATE', 'MOVE'):
            op['parents'] = self._parents(dst or p)
        return op

    def _parents(self, p: Path) -> list[str]:
        missing = []
        for parent in p.parents:
            if self._exists(parent):
                q = self.lookup(parent)
                if q is not None and q.exists() and not q.is_dir():
                    raise NotADirectoryError(parent)
                break
            missing.append(str(parent))
        return missing

    def stage(self, p: Path, home: Home, *, create: bool, store: bool = False,
              copy_from: Path | None = None, directory_mode: int | None = None) -> Path:
        """Copy on first write; aliases of a real file return the same staged path."""
        q = self.lookup(p)
        exists = self._exists(p)
        if create and exists:
            raise FileExistsError(p)
        if not create and not exists:
            raise FileNotFoundError(p)
        if q is not None and q in self.stages:
            if q.is_dir():
                raise IsADirectoryError(p)
            self.text_copies.pop(q, None)
            self.verbatim.discard(q)  # A further writable handle no longer promises a verbatim copy.
            return q
        op = self._op('REPLACE' if exists else 'CREATE', p, home)
        s = Path(op['stage'])
        kind = 'store' if store else 'copy' if exists else 'create'
        if directory_mode is not None:
            kind = 'directory'
            self.directories.add(s)
        self.journal.append(self.txn, 'STAGED', dict(path=str(p), base=op['base'], stage=str(s), kind=kind))
        private_directory(s.parent)
        if exists:
            if q is None or not q.is_file():
                raise IsADirectoryError(p)
            self.grant_read(q, p, home)
            digest = copy_file(q, s, writable=True, fingerprint=True)
            assert digest is not None
            granted = self.read_grants.get(q)
            self.preimages[s] = digest, granted[2]['before'] if granted else q.stat().st_mode & 0o7777
            self.replacements[q] = s
            if p in self.modes:
                self.stage_modes[s] = self.modes.pop(p)
                s.chmod(self.stage_modes[s][1]['after'])
                self.chmod_stages.add(s)
        elif directory_mode is not None:
            s.mkdir(mode=directory_mode)
            if os.name != 'nt':
                s.chmod(directory_mode)
        elif copy_from is not None:
            copy_file(copy_from, s)
            self.verbatim.add(s)
        else:
            create_private_file(s)
        self.ops.append(op)
        self.stages[s] = q if exists else None
        return s

    def copy(self, src: Path, dst: Path, home: Home) -> None:
        """Record an ordinary CREATE; the verbatim parse exemption is verification-only state."""
        source = self.lookup(src)
        if self.is_dir(src):
            raise IsADirectoryError(src)
        if source is None or not source.is_file():
            raise FileNotFoundError(src)
        self.grant_read(source, src, home)
        stage = self.stage(dst, home, create=True, copy_from=source)
        if src in self.modes:
            stage.chmod(self.modes[src][1]['after'])

    def copy_text(self, src: Path, dst: Path, home: Home, encoding: str, newline: str) -> None:
        source = self.lookup(src)
        if source is None:
            raise FileNotFoundError(src)
        self.grant_read(source, src, home)
        raw = source.read_bytes()
        data = transform(raw, encoding, newline)
        stage = self.stage(dst, home, create=True)
        stage.write_bytes(data)
        self.text_copies[stage] = (source, hashlib.sha256(raw).digest(), encoding, newline)

    def text_verified(self, stage: Path) -> bool:
        if stage not in self.text_copies:
            return False
        source, digest, encoding, newline = self.text_copies[stage]
        # A later edit (including through a moved alias) lives in its own stage.
        source = self.replacements.get(source, source)
        raw = source.read_bytes()
        if hashlib.sha256(raw).digest() != digest:
            return False
        if stage.read_bytes() != transform(raw, encoding, newline):
            raise VerificationError(f'text transfer differs from source: {stage.name}')
        return True

    def remove(self, p: Path, home: Home) -> None:
        """Hide an entry now; preserve the original until commit."""
        if not self._exists(p):
            raise FileNotFoundError(p)
        self.ops.append(self._op('DELETE', p, home))
        self.modes = {q: v for q, v in self.modes.items() if not q.is_relative_to(p)}

    def move(self, a: Path, b: Path, home: Home) -> None:
        """Schedule an atomic entry rename without following a leaf link."""
        if not self._exists(a):
            raise FileNotFoundError(a)
        if self._exists(b):
            raise FileExistsError(b)
        if b.is_relative_to(a) or not same_filesystem(a.parent, b.parent):
            raise UpgradeError(f'invalid MOVE: {a} -> {b}')
        self.ops.append(self._op('MOVE', a, home, b))
        self.modes = {b / q.relative_to(a) if q.is_relative_to(a) else q: v
                      for q, v in self.modes.items()}

    def discard(self, p: Path) -> None:
        """Unregister a stage; pre-intent cleanup still owns its reserved slot."""
        if any(p.is_relative_to(h) for h in self.withheld):
            raise ReadOnlyViewError(f'path overlaps held home: {p}')
        s = self.lookup(p)
        candidates = [op for op in self.ops if op['path'] == str(p) and op['kind'] in ('CREATE', 'REPLACE')]
        if not candidates:
            if s in self.stages:
                raise UpgradeError(f'cannot discard a relocated stage: {p}')
            return
        if len(candidates) != 1 or s is None or s != Path(candidates[0]['stage']) or s in self.directories:
            raise UpgradeError(f'cannot discard a directory or structurally edited stage: {p}')
        op = candidates[0]
        sides = self.sidecar_deletes.get(s, [])
        if not self._independent(op, sides):
            raise UpgradeError(f'cannot discard a structurally edited stage or reused sidecar: {p}')
        self.close_store(s)
        original = self.stages.pop(s)
        if original is not None and self.replacements.get(original) == s:
            del self.replacements[original]
        if pending_mode := self.stage_modes.pop(s, None):
            self.modes[p] = pending_mode
        self.preimages.pop(s, None)
        self.sidecar_deletes.pop(s, None)
        self.text_copies.pop(s, None)
        self.stores.discard(s)
        self.verbatim.discard(s)
        self.chmod_stages.discard(s)
        # The discarded CREATE may have supplied an implicit parent to a later operation.
        previous, self.ops = self.ops, []
        for current in previous:
            if current is op or any(current is side for side in sides):
                continue
            if current['kind'] in ('CREATE', 'MOVE'):
                current['parents'] = self._parents(Path(current.get('dst', current['path'])))
            self.ops.append(current)

    def _independent(self, op: Operation, sides: list[Operation]) -> bool:
        paths = {Path(o['path']) for o in (op, *sides)}
        for later in self.ops[self.ops.index(op) + 1:]:
            if any(later is side for side in sides):
                continue
            endpoints = (Path(later['path']), Path(later.get('dst', later['path'])))
            if any(p.is_relative_to(q) or q.is_relative_to(p) for p in paths for q in endpoints):
                return False
        return True

    def close_store(self, stage: Path) -> None:
        for reader in self.stage_readers.pop(stage, ()):
            reader.close()
        if conn := self.connections.pop(stage, None):
            conn.close()

    def store(self, p: Path, home: Home) -> sqlite3.Connection:
        """Let SQLite recover all sidecars on a private copy; tombstone original sidecars together."""
        fresh = self.lookup(p) not in self.stages
        s = self.stage(p, home, create=not self._exists(p), store=True)
        if s not in self.stores:
            for suffix in SIDECARS:
                side = Path(f'{p}{suffix}')
                q = self.lookup(side)
                if q is not None and sidecar_size(q) is not None:
                    self.grant_read(q, side, home)
                    copy_file(q, Path(f'{s}{suffix}'), writable=True)
                    self.remove(side, home)
                    self.sidecar_deletes.setdefault(s, []).append(self.ops[-1])
            self.stores.add(s)
            if fresh and s in self.preimages and s in self.sidecar_deletes:
                # Compare like with like: recovery alone is not a migration.
                # Only rebase a fresh copy, never one a step has already edited.
                with closing(sqlite3.connect(s, autocommit=True)) as db:
                    db.execute('select count(*) from sqlite_schema').fetchone()
                    if db.execute('pragma wal_checkpoint(TRUNCATE)').fetchone()[0]:
                        raise VerificationError('busy WAL during stage recovery')
                self.preimages[s] = sha256_file(s), self.preimages[s][1]
        if s not in self.connections:
            c = sqlite3.connect(s, autocommit=True)
            self.connections[s] = c
            c.execute('PRAGMA foreign_keys=OFF')
            c.execute('PRAGMA temp_store=MEMORY')
        return self.connections[s]

    def close(self, *, checkpoint: bool = False) -> None:
        """Release all stores, optionally requiring committed, checkpointed results."""
        while self.connections:
            _, conn = self.connections.popitem()
            with closing(conn):
                if checkpoint and (conn.in_transaction or conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
                                   .fetchone()[0] != 0):
                    raise VerificationError('open transaction or busy WAL at verification')
