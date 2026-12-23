"""Durable JSONL log. A damaged tail is truncated only on the next append."""

import json
import os
import zlib
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from hermes_upgrade.engine.api import UpgradeError
from hermes_upgrade.lib.fsx import fsync_dir, mkdir, private_directory


class JournalCorruptError(UpgradeError):
    """The journal is corrupt before its final record."""


def canonical(obj: object) -> bytes:
    """Produce the deterministic UTF-8 bytes used for journal checksums and tree stamps."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


class Journal:
    """Append-only wire records; validate all CRCs before allowing any mutation."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.records: list[dict] = []
        self.end = 0
        if not path.exists():
            return
        with path.open('rb') as f:
            for line in f:
                try:
                    r = json.loads(line)
                    crc = r.pop('crc')
                    if (not line.endswith(b'\n') or crc != zlib.crc32(canonical(r))
                            or set(r) != {'seq', 'ts', 'txn', 'type', 'data'}
                            or r['seq'] != len(self.records) + 1):
                        raise ValueError('invalid record')
                    r['crc'] = crc
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    if f.read(1):
                        raise JournalCorruptError(f'{path}: bad record {len(self.records) + 1}') from exc
                    break
                self.records.append(r)
                self.end += len(line)

    def append(self, txn: str, kind: str, data: dict) -> dict:
        """Append one durable record; repair only a damaged trailing fragment before writing."""
        mkdir(self.path.parent)
        seq = len(self.records) + 1
        r = dict(seq=seq, ts=datetime.now(UTC).isoformat(), txn=txn, type=kind, data=data)
        r['crc'] = zlib.crc32(canonical(r))
        with self.path.open('a+b') as f:
            if not self.records and os.name != 'nt':
                os.fchmod(f.fileno(), 0o600)
            f.truncate(self.end)
            line = canonical(r) + b'\n'
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        if not self.records:
            fsync_dir(self.path.parent)
        if os.environ.get('HERMES_UPGRADE_CRASH_AFTER') == str(seq):
            os._exit(70)
        self.end += len(line)
        self.records.append(r)
        return r


def translate(data: dict, path: Callable[[str], str]) -> dict:
    """Map only path-bearing fields; step ids, version strings and hashes are opaque."""
    result = data.copy()
    for key in ('path', 'dst', 'base', 'stage', 'backup', 'temporary', 'skipped_external'):
        if key in data:
            result[key] = path(data[key])
    for key in ('parents', 'skipped_externals', 'sealed_directories'):
        if key in data:
            result[key] = [path(p) for p in data[key]]
    if 'operations' in data:
        result['operations'] = [translate(op, path) for op in data['operations']]
    if 'directory_ids' in data:
        result['directory_ids'] = {path(p): identity for p, identity in data['directory_ids'].items()}
    for key in ('written', 'external_written'):
        if key in data:
            result[key] = {path(p): image for p, image in data[key].items()}
    if 'rollback_seals' in data:
        result['rollback_seals'] = {path(p): change for p, change in data['rollback_seals'].items()}
    return result


class InstallationJournal(Journal):
    """Bind portable wire paths to this invocation's root, never to the writer's cwd."""

    def __init__(self, root: Path) -> None:
        self.root = root
        super().__init__(root / '.upgrade' / 'journal.jsonl')
        for record in self.records:
            data = translate(record['data'], self.decode)
            record['data'] = data
            for op in (data, *data.get('operations', ())):
                for name in ('stage', 'backup'):
                    if name in op:
                        private_directory(Path(op[name]).parent, create=False)

    def encode(self, name: str) -> str:
        """Use a home/work anchor for local paths; retain external real locations verbatim."""
        p = Path(name)
        if not p.is_relative_to(self.root):
            return str(p)
        parts = p.relative_to(self.root).parts
        if parts[:1] == ('.upgrade',):
            return '/'.join(('work', *parts[1:]))
        if len(parts) >= 2 and parts[0] == 'profiles':
            return '/'.join((f'profile:{parts[1]}', *parts[2:]))
        return '/'.join(('root', *parts))

    def decode(self, name: str) -> str:
        """Resolve anchors lexically: a link operation must not dereference its leaf."""
        if Path(name).is_absolute():
            return name
        anchor, *parts = name.split('/')
        if anchor == 'root':
            base = self.root
        elif anchor == 'work':
            base = self.root / '.upgrade'
        elif anchor.startswith('profile:'):
            base = self.root / 'profiles'
            parts.insert(0, anchor.removeprefix('profile:'))
        else:
            raise JournalCorruptError(f'unknown journal path anchor: {anchor}')
        if any(n in ('', '.', '..') or Path(n).name != n or Path(n).drive
               or (os.name == 'nt' and os.path.isreserved(n)) for n in parts):
            raise JournalCorruptError(f'invalid journal path: {name}')
        return str(base.joinpath(*parts))

    def append(self, txn: str, kind: str, data: dict) -> dict:
        """Persist portable data; expose bound locations to the in-process replay engine."""
        record = super().append(txn, kind, translate(data, self.encode))
        record['data'] = data
        return record
