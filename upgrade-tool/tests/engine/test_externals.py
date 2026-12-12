"""Declared external files are part of the migration, not step side effects."""

import stat

import pytest
from driver import Reporter, require, supports

from hermes_upgrade.engine import runner
from hermes_upgrade.engine.api import External, Hold, Migration, ReadOnlyViewError, Step
from hermes_upgrade.engine.home import discover


def test_stage_external_until_commit(tmp_path):
    root = tmp_path / 'home'
    root.mkdir()
    target = tmp_path / 'new' / 'nested' / 'marker'
    fallback = tmp_path / 'fallback'
    fallback.write_bytes(b'old')
    external = External('machine', 'Machine marker', lambda: (target, fallback, tmp_path))

    def needed(ctx):
        view = ctx.external('machine')
        assert view.id == 'machine' and view.locations == (str(target), str(fallback), str(tmp_path))
        assert view.read_bytes() is None and view.read_bytes(1) == b'old' and view.read_bytes(2) is None
        with pytest.raises(KeyError):
            ctx.external('unlisted')
        with pytest.raises(ReadOnlyViewError):
            view.write_bytes(b'bad')
        return True

    def apply(ctx):
        ctx.external('machine').write_bytes(b'new')
        assert not target.parent.exists()
        assert ctx.external('machine').read_bytes() == b'new'
        ctx.home.write_bytes('local', b'new')

    def verify(ctx):
        assert ctx.external('machine').read_bytes() == b'new'
        assert not target.parent.exists()

    inst = discover(root)
    migration = Migration('a', 'b', (Step('s', 's', 'root', needed, apply, verify),), externals=(external,))
    with runner.session(inst, create=False) as session:
        plan, = session.plan([migration], evidence=None)
        assert plan.externals[0].locations == (str(target), str(fallback), str(tmp_path))
        assert not session.status().external_files
    assert not list(root.iterdir()) and not target.parent.exists()
    runner.run(inst, [migration], reporter=Reporter(), evidence=None)
    assert target.read_bytes() == b'new' and fallback.read_bytes() == b'old'
    assert runner.status(inst).external_files == (str(target),)
    runner.rollback(inst, reporter=Reporter())
    assert not (tmp_path / 'new').exists() and not (root / 'local').exists()
    if supports(tmp_path, 'modes'):
        default_file = tmp_path / 'default-file'
        default_file.touch()
        runner.run(inst, [migration], reporter=Reporter(), evidence=None)
        assert stat.S_IMODE(target.stat().st_mode) == stat.S_IMODE(default_file.stat().st_mode)
        assert stat.S_IMODE(target.parent.stat().st_mode) == stat.S_IMODE(root.stat().st_mode)


def migration_for(target, data):
    external = External('machine', 'Marker', lambda: (target,))

    def apply(c):
        c.external(external.id).write_bytes(data)
        c.home.write_bytes('local', data)

    return Migration('a', 'b', (Step('s', 's', 'root', lambda c: True, apply),), externals=(external,))


def test_continue_staging_uses_same_external_across_steps(tmp_path):
    root = tmp_path / 'root'
    root.mkdir()
    marker = tmp_path / 'marker'
    marker.write_bytes(b'old')
    ext = External('machine', 'Marker', lambda: (marker,))

    def verify_needed(c):
        assert c.external('machine').read_bytes() == b'next'
        assert marker.read_bytes() == b'old'
        return True

    migration = Migration('a', 'b', (
        Step('first', 'first', 'root', lambda c: True, lambda c: c.external('machine').write_bytes(b'next')),
        Step('revert', 'revert', 'root', verify_needed, lambda c: c.external('machine').write_bytes(b'old')),
    ), externals=(ext,))
    inst = discover(root)
    runner.run(inst, [migration], reporter=Reporter(), evidence=None)
    assert marker.read_bytes() == b'old' and not runner.status(inst).external_files
    assert not list((root / '.upgrade').glob('txn-*'))


def test_first_external_preimage_and_finalize(tmp_path):
    root = tmp_path / 'root'
    root.mkdir()
    target = tmp_path / 'marker'
    target.write_bytes(b'old')
    modes = supports(tmp_path, 'modes')
    if modes:
        target.chmod(0o640)
    inst = discover(root)
    chain = [migration_for(target, b'first'), migration_for(target, b'second')]
    runner.run(inst, chain, reporter=Reporter(), evidence=None)
    assert target.read_bytes() == b'second'
    if modes:
        assert stat.S_IMODE(target.stat().st_mode) == 0o640
    backups = [p for p in runner.status(inst).backup_locations if 'external' in p.parts]
    assert [p.read_bytes() for p in backups] == [b'old']
    runner.rollback(inst, reporter=Reporter())
    assert target.read_bytes() == b'old' and not (root / 'local').exists()
    if modes:
        assert stat.S_IMODE(target.stat().st_mode) == 0o640
    runner.run(inst, chain, reporter=Reporter(), evidence=None)
    runner.finalize(inst)
    assert not runner.status(inst).external_files
    assert not list((root / '.upgrade').glob('txn-*'))
    runner.rollback(inst, reporter=Reporter())
    assert target.read_bytes() == b'second'


def test_equal_external_write_does_not_stage_or_journal(tmp_path):
    root = tmp_path / 'root'
    root.mkdir()
    target = tmp_path / 'marker'
    target.write_bytes(b'same')
    before = target.stat()
    inst = discover(root)
    runner.run(inst, [migration_for(target, b'same')], reporter=Reporter(), evidence=None)
    after = target.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert not runner.status(inst).external_files
    assert str(target).encode() not in (root / '.upgrade/journal.jsonl').read_bytes()


@pytest.mark.parametrize('foreign', ['edit', 'remove', 'directory', 'redirected-parent'])
def test_external_drift_does_not_refuse_rollback(tmp_path, foreign):
    root = tmp_path / 'root'
    root.mkdir()
    marker = tmp_path / 'outside' / 'nested' / 'marker'
    inst = discover(root)
    runner.run(inst, [migration_for(marker, b'one'), migration_for(marker, b'two')],
               reporter=Reporter(), evidence=None)
    marker.unlink()
    if foreign == 'edit':
        marker.write_bytes(b'foreign')
    elif foreign == 'directory':
        marker.mkdir()
    elif foreign == 'redirected-parent':
        require(tmp_path, 'symlinks')
        other = tmp_path / 'foreign'
        other.mkdir()
        (other / 'marker').write_bytes(b'two')
        marker.parent.rmdir()
        marker.parent.symlink_to(other, target_is_directory=True)
    assert runner.rollback(inst, force=foreign == 'edit', reporter=Reporter()) == (str(marker),)
    assert not (root / 'local').exists()
    if foreign == 'edit':
        assert marker.read_bytes() == b'foreign'
    elif foreign == 'remove':
        assert not marker.parent.parent.exists()
    elif foreign == 'directory':
        assert marker.is_dir()
    else:
        assert marker.parent.is_symlink() and marker.read_bytes() == b'two'


@pytest.mark.parametrize('dangling', [False, True])
def test_external_write_follows_link_and_leaves_link_itself(tmp_path, dangling):
    require(tmp_path, 'symlinks')
    root = tmp_path / 'root'
    root.mkdir()
    link = tmp_path / 'link'
    real = tmp_path / 'other' / 'real'
    if not dangling:
        real.parent.mkdir()
        real.write_bytes(b'old')
    link.symlink_to(real)
    inst = discover(root)
    runner.run(inst, [migration_for(link, b'new')], reporter=Reporter(), evidence=None)
    assert link.is_symlink() and real.read_bytes() == b'new'
    assert runner.status(inst).external_files == (str(real),)
    runner.rollback(inst, reporter=Reporter())
    assert link.is_symlink()
    if dangling:
        assert not real.parent.exists()
    else:
        assert real.read_bytes() == b'old'


def test_rollback_does_not_remove_replaced_parent(tmp_path):
    root = tmp_path / 'root'
    root.mkdir()
    marker = tmp_path / 'outside' / 'nested' / 'marker'
    inst = discover(root)
    runner.run(inst, [migration_for(marker, b'new')], reporter=Reporter(), evidence=None)
    relocated = marker.parent.with_name('relocated')
    marker.parent.rename(relocated)
    marker.parent.mkdir()
    assert runner.rollback(inst, reporter=Reporter()) == (str(marker),)
    assert marker.parent.is_dir()
    assert (relocated / marker.name).read_bytes() == b'new'


def test_held_and_skipped_units_never_write_externals(tmp_path):
    root = tmp_path / 'root'
    (root / 'profiles' / 'held').mkdir(parents=True)
    marker = tmp_path / 'outside'
    external = External('machine', 'Marker', lambda: (marker,))

    def write(c):
        c.external('machine').write_bytes(b'new')

    skip = Step('skip', 'skip', 'each-home', lambda c: False, write)
    held = Step('hold', 'hold', 'each-home', lambda c: not c.home.is_root, write)
    chain = [Migration('a', 'b', (skip, held),
                       holds=(Hold('hold', lambda h: None if h.is_root else 'held'),), externals=(external,))]
    runner.run(discover(root), chain, reporter=Reporter(), evidence=None)
    assert not marker.exists() and not runner.status(discover(root)).external_files

