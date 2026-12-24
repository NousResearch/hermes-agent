"""A failed look at a store's header or companion is unknown: one report, no change, the pair goes on."""

import errno
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest
from test_store_boundaries import CASES, execute, physical, seed, wal_family

from hermes_upgrade.engine.home import View
from hermes_upgrade.engine.runner import MigrationRolledBackError

FAULTS = [errno.EACCES, errno.EIO, errno.ELOOP]
UNKNOWN = 'stored files could not be inspected'


def from_a_pass():
    """Whether a pass (or its framework) makes this look, not the engine's own staging."""
    frame = sys._getframe(2)
    while frame is not None:
        module = frame.f_globals.get('__name__', '')
        if module == 'hermes_upgrade.engine.staging':
            return False
        if module.startswith('hermes_upgrade.passes.'):
            return True
        frame = frame.f_back
    return False


def inject(monkeypatch, operation, path, code):
    """Fail every look a pass makes at ``path``; the engine's own staging is not touched."""
    original = getattr(Path, operation)
    hits = []

    def fail(self, *args, **kwargs):
        if self == path and from_a_pass():
            hits.append(code)
            raise OSError(code, 'injected observation failure')
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, operation, fail)
    return hits


def in_apply_admission():
    """Whether this look belongs to the read-only admission that apply makes for itself."""
    frame, admission, apply = sys._getframe(2), False, False
    while frame is not None:
        if frame.f_globals.get('__name__') == 'hermes_upgrade.passes.api':
            apply |= frame.f_code.co_name == 'apply'
            admission |= frame.f_code.co_name == 'probe' and frame.f_locals.get('admission') is True
        frame = frame.f_back
    return admission and apply


def inject_everywhere(monkeypatch, operation, path, code, *, once=False, when=lambda: True):
    """Fail looks at ``path`` whoever makes them, the engine's own staging included."""
    original = getattr(Path, operation)
    hits = []

    def fail(self, *args, **kwargs):
        if self == path and not (once and hits) and when():
            frame, callers = sys._getframe(1), set()
            while frame is not None:
                callers.add(frame.f_code.co_name)
                frame = frame.f_back
            hits.append(callers)
            raise OSError(code, 'injected observation failure')
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, operation, fail)
    return hits


def stores(root, name, key, *, wal=False):
    bad, good = root / key, root / 'profiles/healthy' / key
    (wal_family if wal else seed)(bad, name)
    seed(good, name)
    return bad, good


def assert_unknown(root, name, target, key, family, good):
    before, healthy = [physical(p) for p in family], good.read_bytes()
    names = {p.name for p in family[0].parent.iterdir()} | {'.upgrade'}
    (owed,) = execute(root, name, target)
    assert (owed.home, owed.kind) == ('root', 'damaged') and f'{key}: {UNKNOWN}' in owed.message
    assert [physical(p) for p in family] == before
    assert {p.name for p in family[0].parent.iterdir()} | {'.upgrade'} == names
    assert good.read_bytes() != healthy


@pytest.mark.parametrize('name,target,key', CASES)
@pytest.mark.parametrize('code', FAULTS)
def test_unreadable_header_is_unknown_not_rollback_mode(tmp_path, monkeypatch, name, target, key, code):
    bad, good = stores(tmp_path, name, key)
    hits = inject(monkeypatch, 'open', bad, code)
    assert_unknown(tmp_path, name, target, key, [bad], good)
    assert hits


@pytest.mark.parametrize('name,target,key', CASES)
@pytest.mark.parametrize('code', FAULTS)
@pytest.mark.parametrize('suffix', ['-wal', '-shm', '-journal'])
def test_unreadable_companion_of_a_wal_store_is_unknown_not_absent(
    tmp_path, monkeypatch, name, target, key, code, suffix,
):
    bad, good = stores(tmp_path, name, key, wal=True)
    side, wal = Path(f'{bad}{suffix}'), Path(f'{bad}-wal')
    if suffix != '-wal':
        side.write_bytes(b'')
    hits = inject(monkeypatch, 'lstat', side, code)
    assert_unknown(tmp_path, name, target, key, list(dict.fromkeys([bad, wal, side])), good)
    assert hits


@pytest.mark.parametrize('name,target,key', [case for case in CASES if case[0] != 'responses-open'])
@pytest.mark.parametrize('code', FAULTS)
def test_unused_shm_of_a_rollback_store_is_not_asked_about(tmp_path, monkeypatch, name, target, key, code):
    bad, _ = stores(tmp_path, name, key)
    side = Path(f'{bad}-shm')
    side.write_bytes(b'ignored')
    before, unused = bad.read_bytes(), physical(side)
    inject(monkeypatch, 'lstat', side, code)
    assert execute(tmp_path, name, target) == ()
    assert bad.read_bytes() != before and physical(side) == unused


@pytest.mark.parametrize('name,target,key', CASES)
@pytest.mark.parametrize('wal', [False, True], ids=['rollback', 'wal'])
def test_control_store_converts_without_a_report(tmp_path, name, target, key, wal):
    bad, good = stores(tmp_path, name, key, wal=wal)
    before = physical(bad), good.read_bytes()
    assert execute(tmp_path, name, target) == ()
    assert physical(bad) != before[0] and good.read_bytes() != before[1]
    with closing(sqlite3.connect(bad)) as db:
        assert db.execute('PRAGMA integrity_check').fetchall() == [('ok',)]


@pytest.mark.parametrize('name,target,key', CASES)
def test_main_nobody_can_look_at_is_unknown_not_absent(tmp_path, monkeypatch, name, target, key):
    bad, good = stores(tmp_path, name, key)
    hits = inject(monkeypatch, 'lstat', bad, errno.EIO)
    before, healthy = bad.read_bytes(), good.read_bytes()
    (owed,) = execute(tmp_path, name, target)
    assert hits and f'{key}: {UNKNOWN}' in owed.message
    assert bad.read_bytes() == before and good.read_bytes() != healthy


@pytest.mark.parametrize('name,target,key', CASES)
@pytest.mark.parametrize('when', [from_a_pass, in_apply_admission], ids=['first look', 'apply admission'])
def test_a_refusal_at_admission_is_the_outcome_for_the_pair(tmp_path, monkeypatch, name, target, key, when):
    bad, good = stores(tmp_path, name, key)
    hits = inject_everywhere(monkeypatch, 'open', bad, errno.EIO, once=True, when=when)
    written = []
    store = View.store

    def record(view, rel):
        written.append(view.home.path / rel)
        return store(view, rel)

    monkeypatch.setattr(View, 'store', record)
    assert_unknown(tmp_path, name, target, key, [bad], good)
    assert len(hits) == 1 and bad not in written and good in written
    # No retry inside the pair; the next one decides afresh and converts.
    before = bad.read_bytes()
    assert execute(tmp_path, name, target) == ()
    assert bad.read_bytes() != before


@pytest.mark.parametrize('name,target,key', [case for case in CASES if case[0] != 'responses-open'])
@pytest.mark.parametrize('code', FAULTS)
def test_unused_companion_staging_cannot_look_at_does_not_block(
    tmp_path, monkeypatch, name, target, key, code,
):
    bad, good = stores(tmp_path, name, key)
    side = Path(f'{bad}-shm')
    side.write_bytes(b'')
    before, healthy, unused = bad.read_bytes(), good.read_bytes(), physical(side)
    hits = inject_everywhere(monkeypatch, 'lstat', side, code)
    assert execute(tmp_path, name, target) == ()
    monkeypatch.undo()
    assert good.read_bytes() != healthy and bad.read_bytes() != before and physical(side) == unused
    assert any('_stage_store' in callers for callers in hits)


@pytest.mark.parametrize('name,target,key', CASES)
@pytest.mark.parametrize('code', FAULTS)
@pytest.mark.parametrize('suffix', ['-journal', '-wal'])
def test_companion_that_decides_the_recovery_keeps_the_store(
    tmp_path, monkeypatch, name, target, key, code, suffix,
):
    """A hot journal is always replayed, and a nonempty -wal alone puts a store in WAL mode."""
    bad, good = stores(tmp_path, name, key)
    side = Path(f'{bad}{suffix}')
    side.write_bytes(b'')
    hits = inject_everywhere(monkeypatch, 'lstat', side, code)
    before, healthy = bad.read_bytes(), good.read_bytes()
    (owed,) = execute(tmp_path, name, target)
    monkeypatch.undo()
    assert hits and f'{key}: {UNKNOWN}' in owed.message
    assert bad.read_bytes() == before and side.exists() and good.read_bytes() != healthy


@pytest.mark.parametrize('name,target,key', CASES)
def test_failed_staging_is_fatal_not_an_unknown_store(tmp_path, monkeypatch, name, target, key):
    bad, good = stores(tmp_path, name, key)
    before = physical(bad), physical(good)
    store = View.store

    def full(view, rel):
        if view.is_root:
            raise OSError(errno.ENOSPC, 'no space left')
        return store(view, rel)

    monkeypatch.setattr(View, 'store', full)
    with pytest.raises(MigrationRolledBackError) as caught:
        execute(tmp_path, name, target)
    assert caught.value.cause.errno == errno.ENOSPC
    assert (physical(bad), physical(good)) == before
