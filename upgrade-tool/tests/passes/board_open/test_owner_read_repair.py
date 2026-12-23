"""Review EG2, owner ruling A: the preflight's owner-read repair feeds the tagged open in the same pair.

The release adds owner read and write and then opens the board (v1.0.2:sqlite_support.py:999-1018).
The write pass stages that repair, the engine journals it as a read grant before the live board
changes, and the pair reads the repaired board, runs header, integrity and schema work and the
tagged open. A pair that does not commit restores the original mode; so does rollback. A readable
board (only owner write missing) is repaired and opened without a grant.
"""

import json
import os
import sqlite3
import stat
import subprocess
import sys
from contextlib import closing
from dataclasses import replace

import pytest
from test_board_open import migrate
from test_second_review import named

from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, rollback
from hermes_upgrade.passes import board_open
from hermes_upgrade.passes.machine import Machine


class _Quiet:
    def __getattr__(self, _):
        return lambda *args, **kwargs: None


def _owner_modes(monkeypatch):
    machine = Machine.current()
    if not machine.platform.posix_modes or os.name == 'nt' or os.geteuid() == 0:
        pytest.skip('owner read checks need a non-root POSIX user')
    monkeypatch.setattr(Machine, 'current', classmethod(lambda cls: replace(machine, user_id=os.geteuid())))


def _board(path, member):
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute('create table source(x)')
        db.execute('insert into source values (17)')
        if member == '-wal':
            db.execute('pragma journal_mode=wal')
            db.execute('pragma wal_autocheckpoint=0')
            db.execute('insert into source values (19)')
        images = {p.name: p.read_bytes() for p in path.parent.glob(path.name + '*')}
    for name, data in images.items():
        (path.parent / name).write_bytes(data)
    return images


def _identity(path):
    return {p.name: (p.stat().st_ino, p.stat().st_mtime_ns, stat.S_IMODE(p.stat().st_mode))
            for p in sorted(path.parent.glob(path.name + '*'))}


def _contents(path):
    for p in path.parent.glob(path.name + '*'):
        p.chmod(stat.S_IMODE(p.stat().st_mode) | stat.S_IRUSR)
    return {p.name: p.read_bytes() for p in path.parent.glob(path.name + '*')}


def _journal(root):
    return [json.loads(line) for line in (root / '.upgrade/journal.jsonl').read_text().splitlines()]


def _opened(board, scratch):
    """Rows and the tagged schema of the published family, read from a copy (no sidecar is created)."""
    scratch.mkdir()
    for p in board.parent.glob(board.name + '*'):
        (scratch / p.name).write_bytes(p.read_bytes())
    with closing(sqlite3.connect(scratch / board.name, autocommit=True)) as db:
        rows = [r[0] for r in db.execute('select x from source order by x')]
        return rows, db.execute('select count(*) from tasks').fetchone()[0]


@pytest.mark.parametrize('target', ['0.20.1', '1.0.2'])
@pytest.mark.parametrize('mode', [0o220, 0o200], ids=['0220', '0200'])
@pytest.mark.parametrize('member', ['', '-wal'], ids=['main', 'wal'])
def test_owner_read_repair_feeds_the_tagged_open(tmp_path, monkeypatch, target, mode, member):
    _owner_modes(monkeypatch)
    root = tmp_path / 'home'
    board = root / 'kanban.db'
    peer = named(root, 'peer')
    images = _board(board, member)
    subject = board.with_name(board.name + member)
    main_mode = stat.S_IMODE(board.stat().st_mode)
    subject.chmod(mode)
    before = _identity(board)

    assert migrate(root, target) == (False, ())

    # The repaired board was read, its committed WAL frames included, and opened by the tag.
    assert _opened(board, tmp_path / 'read') == ([17] if not member else [17, 19], 0)
    repaired = mode | stat.S_IRUSR | stat.S_IWUSR
    assert stat.S_IMODE(board.stat().st_mode) == (repaired if not member else main_mode)
    if subject.exists():
        assert stat.S_IMODE(subject.stat().st_mode) == repaired
    log = _journal(root)
    types = [r['type'] for r in log]
    grants = [r['data'] for r in log if r['type'] == 'READ_GRANT']
    assert [(g['path'], g['change']['before'], g['change']['after']) for g in grants] == [
        (f'root/{subject.name}', mode, repaired)]
    assert types.index('READ_GRANT') < types.index('COMMIT_INTENT')
    assert peer.exists()
    rollback(discover(root), reporter=_Quiet())
    assert _identity(board) == before and not peer.exists()
    assert _contents(board) == images


@pytest.mark.parametrize('member', ['', '-wal'], ids=['main', 'wal'])
def test_readable_board_missing_owner_write_is_still_repaired_and_opened(tmp_path, monkeypatch, member):
    _owner_modes(monkeypatch)
    board = tmp_path / 'kanban.db'
    peer = named(tmp_path, 'peer')
    _board(board, member)
    subject = board.with_name(board.name + member)
    subject.chmod(0o440)
    main_mode = 0o640 if not member else stat.S_IMODE(board.stat().st_mode)
    assert migrate(tmp_path, '1.0.2') == (False, ())
    # The opened WAL is checkpointed into the main at publication; a surviving member keeps the repair.
    assert stat.S_IMODE(board.stat().st_mode) == main_mode
    if subject.exists():
        assert stat.S_IMODE(subject.stat().st_mode) == 0o640
    # Readable: no read grant was needed.
    assert 'READ_GRANT' not in [r['type'] for r in _journal(tmp_path)]
    with closing(sqlite3.connect(board.as_uri() + '?mode=ro', uri=True)) as db:
        rows = db.execute('select x from source order by x').fetchall()
        assert db.execute('select count(*) from tasks').fetchone() == (0,)
    assert rows == ([(17,)] if not member else [(17,), (19,)])
    assert peer.exists()


_CHILD = '''
import os
import sys
from dataclasses import replace
from pathlib import Path

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import registry
from hermes_upgrade.passes.machine import Machine

class Quiet:
    def __getattr__(self, _):
        return lambda *a, **k: None

machine = Machine.current()
Machine.current = classmethod(lambda cls: replace(machine, user_id=os.geteuid()))
target = '1.0.2'
(step,) = (s for s in registry.steps(target) if s.id == 'board-open')
install = discover(Path(sys.argv[1]))
run(install, [Migration(RELEASES[RELEASES.index(target) - 1], target, (step,))], reporter=Quiet(),
    evidence=detect(install))
'''


@pytest.mark.parametrize('member', ['', '-wal'], ids=['main', 'wal'])
def test_interrupted_board_pair_restores_the_mode_or_completes_the_open(tmp_path, monkeypatch, member):
    """Cuts right after the grant record (before the chmod), before the intent, at it and in every op."""
    _owner_modes(monkeypatch)
    gold = tmp_path / 'gold'
    gold.mkdir()
    _board(gold / 'kanban.db', member)
    (gold / ('kanban.db' + member)).chmod(0o220)
    subprocess.run([sys.executable, '-c', _CHILD, str(gold)], check=True, timeout=120)
    log = _journal(gold)
    grant = next(r['seq'] for r in log if r['type'] == 'READ_GRANT')
    verified = next(r['seq'] for r in log if r['type'] == 'VERIFIED')
    intent = next(r for r in log if r['type'] == 'COMMIT_INTENT')
    cuts = [('HERMES_UPGRADE_CRASH_AFTER', grant), ('HERMES_UPGRADE_CRASH_AFTER', grant + 1),
            ('HERMES_UPGRADE_CRASH_AFTER', verified), ('HERMES_UPGRADE_CRASH_AFTER', intent['seq'])]
    cuts += [('HERMES_UPGRADE_CRASH_IN_OP', i) for i in range(len(intent['data']['operations']))]
    for i, (variable, value) in enumerate(cuts):
        committed = variable == 'HERMES_UPGRADE_CRASH_IN_OP' or value == intent['seq']
        for undo in (False, True):
            root = tmp_path / f'cut-{i}-{undo}'
            root.mkdir()
            board = root / 'kanban.db'
            images = _board(board, member)
            subject = root / ('kanban.db' + member)
            subject.chmod(0o220)
            before = _identity(board)
            child = subprocess.run([sys.executable, '-c', _CHILD, str(root)],
                                   env={**os.environ, variable: str(value)}, timeout=120)
            assert child.returncode == 70, (variable, value)
            if (variable, value) == ('HERMES_UPGRADE_CRASH_AFTER', grant):
                assert stat.S_IMODE(subject.stat().st_mode) == 0o220
            recover(discover(root), rollback=undo, reporter=_Quiet())
            if committed and not undo:
                assert _opened(board, tmp_path / f'read-{i}') == ([17] if not member else [17, 19], 0)
                rollback(discover(root), reporter=_Quiet())
            assert _identity(board) == before, (variable, value, undo)
            assert _contents(board) == images


# Review EG2-03: with the board-discard follow-up, a tagged configuration failure after the
# repaired board was read discards the stage but keeps the mode repair (v1.0.2:sqlite_support.py:
# 999-1018 repairs before the open). The board stops with one scoped line; the peer is created.
@pytest.mark.parametrize(('member', 'mode'), [('', 0o220), ('-wal', 0o220), ('', 0o440)],
                         ids=['main-0220', 'wal-0220', 'main-0440'])
def test_configuration_failure_after_owner_read_repair_keeps_the_repair(tmp_path, monkeypatch, member, mode):
    _owner_modes(monkeypatch)
    root = tmp_path / 'home'
    board = root / 'kanban.db'
    peer = named(root, 'peer')
    images = _board(board, member)
    subject = board.with_name(board.name + member)
    subject.chmod(mode)
    before = _identity(board)
    configure = board_open._configure
    seen = []

    def fail(db, ctx, member_, machine):
        if member_.key == 'kanban.db':
            seen.append([r[0] for r in db.execute('select x from source order by x')])
            assert db.execute('pragma integrity_check').fetchall() == [('ok',)]
            raise sqlite3.OperationalError('configuration failed')
        return configure(db, ctx, member_, machine)

    monkeypatch.setattr(board_open, '_configure', fail)
    skipped, owed = migrate(root, '1.0.2')
    assert not skipped and seen == [[17] if not member else [17, 19]]
    assert len(owed) == 1 and 'kanban.db' in owed[0].message
    assert peer.exists()
    # The stage was discarded: same inodes and bytes, the repair alone was kept.
    after = _identity(board)
    assert {k: v[0] for k, v in after.items()} == {k: v[0] for k, v in before.items()}
    assert stat.S_IMODE(subject.stat().st_mode) == mode | stat.S_IRUSR | stat.S_IWUSR
    grants = [r['data']['change'] for r in _journal(root) if r['type'] == 'READ_GRANT']
    assert [(g['before'], g['after']) for g in grants] == ([] if mode & stat.S_IRUSR else [(mode, 0o620)])
    assert _contents(board) == images
    for p in board.parent.glob(board.name + '*'):
        p.chmod(after[p.name][2])
    rollback(discover(root), reporter=_Quiet())
    assert _identity(board) == before and not peer.exists()
    assert _contents(board) == images
