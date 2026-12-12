"""Ordered virtual filesystem edits. No migration writes an original."""

import hashlib
import os
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from hermes_upgrade.engine.api import EntryInfo, ReadOnlyViewError, UpgradeError, VerificationError
from hermes_upgrade.engine.home import SIDECARS, Home, Installation, sidecar_size
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.lib.fsx import (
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


def transform(raw: bytes, encoding: str, newline: str) -> bytes:
    if encoding not in ('utf-8', 'utf-8-sig') or newline not in ('\n', '\r\n'):
        raise ValueError('unsupported text transfer')
    return raw.decode(encoding).replace('\r\n', '\n').replace('\r', '\n').replace('\n', newline).encode()


class Overlay:
    def __init__(self, installation: Installation, journal: Journal, txn: str) -> None:
        self.work = installation.root / '.upgrade'
        self.journal = journal
        self.txn = txn
        self.withheld: tuple[Path, ...] = ()
        self.ops: list[Operation] = []
        self.next_slot = 0
        self.stage_modes: dict[Path, tuple[Home, ModeChange]] = {}
        self.modes: dict[Path, tuple[Home, ModeChange]] = {}
        self.chmod_stages: set[Path] = set()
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
        return self.modes[p][1]['after'] if p in self.modes else default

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
            digest = copy_file(q, s, writable=True, fingerprint=True)
            assert digest is not None
            self.preimages[s] = digest, q.stat().st_mode & 0o7777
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
        stage = self.stage(dst, home, create=True, copy_from=source)
        if src in self.modes:
            stage.chmod(self.modes[src][1]['after'])

    def copy_text(self, src: Path, dst: Path, home: Home, encoding: str, newline: str) -> None:
        source = self.lookup(src)
        if source is None:
            raise FileNotFoundError(src)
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
