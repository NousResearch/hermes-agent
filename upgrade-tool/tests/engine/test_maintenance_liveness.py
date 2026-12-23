"""Liveness and messages of the maintenance commands (rulings R14a-3..R14a-5), through the real CLI.

Crash cells run this file as a subprocess: ``python test_maintenance_liveness.py <home> <scenario>``.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter, require

from hermes_upgrade.cli import main
from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run, status


@pytest.fixture(autouse=True)
def private_rendezvous(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_GATEWAY_LOCK_DIR', str(tmp_path / 'unused-locks'))


def is_root():
    """POSIX root bypasses mode checks; Windows has no effective uid."""
    return hasattr(os, 'geteuid') and os.geteuid() == 0


def require_mode_zero(tmp_path):
    require(tmp_path, 'modes')
    if is_root():
        pytest.skip('mode zero does not restrict root')


def hold(lock):
    """Take the scheduler's lock the way Hermes does (POSIX flock); None where flock is unavailable."""
    try:
        import fcntl
    except ImportError:
        return None
    holder = lock.open('rb')
    fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return holder


def home(tmp_path):
    root = tmp_path / 'home'
    (root / 'D').mkdir(parents=True)
    (root / 'D/f.txt').write_bytes(b'f')
    (root / 'other.txt').write_bytes(b'o1')
    return root


def migrate(root, apply, source='a', target='b'):
    run(discover(root), (Migration(source, target, (Step('s', 's', 'root', lambda c: True, apply),)),),
        reporter=Reporter(), evidence=None)


def move_and_rewrite(c):
    c.home.move('D', 'E')
    c.home.write_bytes('other.txt', b'o2')


def seal_cron(c):
    c.home.write_bytes('other.txt', b'o2')
    c.home.chmod('cron', 0)


def seal_private(c):
    c.home.write_bytes('other.txt', b'o2')
    c.home.chmod('private', 0)


def add_later(c):
    c.home.write_bytes('later.txt', b'later')


def enter_cron(c):
    c.home.move('staged', 'cron')


# scenario: (apply, source, target, environment of the crashing child)
SCENARIOS = {
    'move': (move_and_rewrite, 'a', 'b', {'HERMES_UPGRADE_CRASH_IN_OP': '0'}),
    'seal-cron': (seal_cron, 'a', 'b', {'HERMES_UPGRADE_CRASH_IN_OP': '1'}),  # op 1: the seal is applied
    'seal-private': (seal_private, 'a', 'b', {'HERMES_UPGRADE_CRASH_IN_OP': '1'}),
    'add-later': (add_later, 'b', 'c', {'HERMES_UPGRADE_CRASH_IN_OP': '0'}),
    'enter-cron': (enter_cron, 'b', 'c', {}),  # exits right after its COMMIT_INTENT, nothing applied
}


def crash(root, scenario):
    env = dict(os.environ, **SCENARIOS[scenario][3])
    worker = subprocess.run([sys.executable, __file__, root, scenario], env=env, capture_output=True,
                            check=False)
    assert worker.returncode == 70, worker.stderr


def pending(root):
    crash(root, 'move')


def committed(root):
    def apply(c):
        c.home.write_bytes('other.txt', b'o2')

    migrate(root, apply)


def user_data(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() if p.is_file() else None
            for p in sorted(root.rglob('*')) if '.upgrade' not in p.parts and p.name != 'gateway.pid'}


def inconclusive(root):
    record = root / 'gateway.pid'
    record.write_text('{}')
    record.chmod(0)
    return record


@pytest.mark.parametrize('command', [['recover'], ['recover', '--rollback'], ['rollback'], ['finalize']])
def test_pending_publication_is_not_touched_while_liveness_is_inconclusive(tmp_path, capsys, command):
    require_mode_zero(tmp_path)
    root = home(tmp_path)
    pending(root)
    before = user_data(root)
    record = inconclusive(root)
    try:
        assert main([*command, '--home', str(root)]) == 3
        err = capsys.readouterr().err
        assert 'gateway.pid' in err and '--assume-stopped' in err
        assert user_data(root) == before
        assert main([*command, '--home', str(root), '--assume-stopped']) == 0
        assert user_data(root) != before
    finally:
        record.chmod(0o600)


def test_run_does_not_complete_a_pending_pair_before_its_liveness_check(tmp_path, capsys):
    require_mode_zero(tmp_path)
    root = home(tmp_path)
    pending(root)
    before = user_data(root)
    record = inconclusive(root)
    try:
        assert main(['run', '--home', str(root)]) == 3
        assert 'gateway.pid' in capsys.readouterr().err
        assert user_data(root) == before
    finally:
        record.chmod(0o600)


def test_rollback_refuses_on_inconclusive_liveness_and_accepts_the_override(tmp_path, capsys):
    require_mode_zero(tmp_path)
    root = home(tmp_path)
    committed(root)
    record = inconclusive(root)
    try:
        assert main(['rollback', '--home', str(root)]) == 3
        output = capsys.readouterr()
        assert '--assume-stopped' in output.err
        assert 'retained backups' not in output.out  # nothing claims to restore before a refusal
        assert (root / 'other.txt').read_bytes() == b'o2'
        assert main(['rollback', '--home', str(root), '--assume-stopped']) == 0
        output = capsys.readouterr()
        assert 'Baseline restored.' in output.out and 'Restored from retained backups' in output.out
        assert (root / 'other.txt').read_bytes() == b'o1'
    finally:
        record.chmod(0o600)


def test_unreadable_directory_holding_a_liveness_path_is_inconclusive(tmp_path, capsys):
    require_mode_zero(tmp_path)
    root = home(tmp_path)
    committed(root)
    cron = root / 'cron'
    cron.mkdir()
    cron.chmod(0)  # not sealed by the upgrade: a lock inside cannot be ruled out
    try:
        assert main(['rollback', '--home', str(root)]) == 3
        assert '--assume-stopped' in capsys.readouterr().err
        assert (root / 'other.txt').read_bytes() == b'o2'
    finally:
        cron.chmod(0o700)


def test_rollback_inspects_a_journal_owned_seal_for_held_locks(tmp_path, capsys):
    pytest.importorskip('fcntl', reason='the held-lock witness uses POSIX flock')
    require_mode_zero(tmp_path)
    root = home(tmp_path)
    cron = root / 'cron'
    cron.mkdir()
    lock = cron / '.tick.lock'
    lock.write_bytes(b'')
    holder = hold(lock)  # a live process taken before the seal
    migrate(root, seal_cron)
    try:
        assert cron.stat().st_mode & 0o777 == 0
        assert main(['rollback', '--home', str(root)]) == 3
        assert '.tick.lock' in capsys.readouterr().err
        assert (root / 'other.txt').read_bytes() == b'o2'
        assert cron.stat().st_mode & 0o777 == 0  # closed again after the inspection
        holder.close()
        assert main(['rollback', '--home', str(root)]) == 0
        assert (root / 'other.txt').read_bytes() == b'o1'
    finally:
        holder.close()
        if cron.exists():
            cron.chmod(0o700)


# EF1: without opened seals, a known lock path inside a journal-owned seal is inconclusive (R14a-3).

def sealed_cron_home(tmp_path):
    root = home(tmp_path)
    (root / 'cron').mkdir()
    (root / 'cron/.tick.lock').write_bytes(b'')
    return root


def journal_bytes(root):
    return (root / '.upgrade/journal.jsonl').read_bytes()


def outside_cron(root):
    return {k: v for k, v in user_data(root).items() if not k.startswith('cron')}


@pytest.mark.parametrize('case', ['recover', 'recover-rollback', 'finalize',
                                  'rollback-pending', 'rollback-force'])
def test_known_lock_path_under_an_unopened_seal_is_inconclusive(tmp_path, capsys, case):
    require_mode_zero(tmp_path)
    root = sealed_cron_home(tmp_path)
    holder = hold(root / 'cron/.tick.lock')  # where available: the scheduler took it before the seal
    command = {'recover': ['recover'], 'recover-rollback': ['recover', '--rollback'],
               'finalize': ['finalize'], 'rollback-pending': ['rollback'],
               'rollback-force': ['rollback', '--force']}[case]
    try:
        if case.startswith('rollback'):
            migrate(root, seal_cron)  # committed seal
            if case == 'rollback-pending':
                crash(root, 'add-later')  # a later pair interrupted before its acknowledgement
        else:
            crash(root, 'seal-cron')  # the pending pair's seal is applied, not acknowledged
        assert (root / 'cron').stat().st_mode & 0o777 == 0
        was_pending = bool(status(discover(root)).pending)
        journal, data = journal_bytes(root), outside_cron(root)
        assert main([*command, '--home', str(root)]) == 3
        err = capsys.readouterr().err
        assert 'cron' in err and '--assume-stopped' in err
        # Nothing was completed, undone or resealed: the journal and the data are untouched.
        assert journal_bytes(root) == journal and outside_cron(root) == data
        assert bool(status(discover(root)).pending) == was_pending
        assert (root / 'cron').stat().st_mode & 0o777 == 0
        if holder:
            holder.close()
        assert main([*command, '--home', str(root), '--assume-stopped']) == 0
        assert not status(discover(root)).pending
        expected = b'o1' if case in ('recover-rollback', 'rollback-pending', 'rollback-force') else b'o2'
        assert (root / 'other.txt').read_bytes() == expected
    finally:
        if holder:
            holder.close()
        if (root / 'cron').exists():
            (root / 'cron').chmod(0o700)


def test_unopened_seal_without_a_known_liveness_path_does_not_block_recovery(tmp_path):
    require_mode_zero(tmp_path)
    root = home(tmp_path)
    (root / 'private').mkdir()
    (root / 'private/notes.txt').write_bytes(b'n')
    crash(root, 'seal-private')
    try:
        assert (root / 'private').stat().st_mode & 0o777 == 0
        assert main(['recover', '--home', str(root)]) == 0
        assert not status(discover(root)).pending
        assert (root / 'other.txt').read_bytes() == b'o2'
    finally:
        (root / 'private').chmod(0o700)


def test_rollback_checks_again_after_recovery_makes_a_lock_visible(tmp_path, capsys):
    """The check before completing a pending pair does not stand in for the rollback's own check."""
    pytest.importorskip('fcntl', reason='the held-lock witness uses POSIX flock')
    root = home(tmp_path)
    (root / 'staged').mkdir()
    (root / 'staged/.tick.lock').write_bytes(b'')
    committed(root)
    holder = hold(root / 'staged/.tick.lock')
    try:
        crash(root, 'enter-cron')  # pending: renames staged -> cron on completion
        assert (root / 'staged').exists() and not (root / 'cron').exists()
        assert main(['rollback', '--home', str(root)]) == 3
        assert 'cron' in capsys.readouterr().err
        assert (root / 'cron/.tick.lock').exists()  # the pending pair was completed first
        assert not status(discover(root)).pending
        assert (root / 'other.txt').read_bytes() == b'o2'  # but nothing was rolled back
        holder.close()
        assert main(['rollback', '--home', str(root)]) == 0
        assert (root / 'other.txt').read_bytes() == b'o1'
        assert (root / 'staged/.tick.lock').exists() and not (root / 'cron').exists()
    finally:
        holder.close()


def test_failed_completion_names_the_undo(tmp_path, capsys):
    root = home(tmp_path)
    pending(root)
    (root / 'D').mkdir()  # another process recreates the source: completion cannot finish
    assert main(['recover', '--home', str(root)]) == 6
    err = capsys.readouterr().err
    assert 'recover --rollback' in err


def _child(root, scenario):
    apply, source, target, _ = SCENARIOS[scenario]
    if scenario == 'enter-cron':
        from hermes_upgrade.engine.journal import Journal

        append = Journal.append

        def crash_after_intent(self, txn, kind, data):
            record = append(self, txn, kind, data)
            if kind == 'COMMIT_INTENT':
                os._exit(70)
            return record

        Journal.append = crash_after_intent
    migrate(Path(root), apply, source, target)


if __name__ == '__main__':
    _child(*sys.argv[1:])
