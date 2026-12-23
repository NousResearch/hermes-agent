import hashlib
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from driver import require

from hermes_upgrade.cli import main
from hermes_upgrade.engine.journal import Journal


def test_cli_rolls_back_current_seal_on_runtime_directory(tmp_path, capsys, monkeypatch):
    from driver import Reporter

    from hermes_upgrade.engine.api import Migration, Step
    from hermes_upgrade.engine.home import discover
    from hermes_upgrade.engine.runner import run

    require(tmp_path, 'modes')
    monkeypatch.setenv('HERMES_GATEWAY_LOCK_DIR', str(tmp_path / 'unused-locks'))
    cron = tmp_path / 'cron'

    def apply(ctx):
        ctx.home.mkdir('cron', mode=0)
        ctx.home.write_bytes('cron/data', b'new')

    migration = Migration('a', 'b', (Step('seal', 'seal', 'root', lambda c: True, apply),))
    try:
        run(discover(tmp_path), (migration,), reporter=Reporter(), evidence=None)
        assert stat.S_IMODE(cron.stat().st_mode) == 0
        assert main(['rollback', '--home', str(tmp_path)]) == 0
        output = capsys.readouterr()
        assert not output.err and 'Baseline restored.' in output.out
        assert not cron.exists()
    finally:
        if cron.exists():
            cron.chmod(0o700)


@pytest.mark.parametrize('pending', [False, True])
def test_legacy_opaque_journal_refuses_without_touching_home(tmp_path, capsys, monkeypatch, pending):
    monkeypatch.setenv('HERMES_GATEWAY_LOCK_DIR', str(tmp_path / 'unused-locks'))
    require(tmp_path, 'modes')
    if os.geteuid() == 0:
        pytest.skip('mode zero does not prevent root verification')

    script = Path(__file__).with_name('test_restrictive_modes.py')
    proc = subprocess.run([sys.executable, script, tmp_path, 'run'], capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr
    locked = tmp_path / 'locked'
    log = tmp_path / '.upgrade/journal.jsonl'
    rows = Journal(log).records
    info = locked.stat()
    token = f'{info.st_dev}:{info.st_ino}:{info.st_mtime_ns}'.encode()
    opaque = {'kind': 'opaque-dir', 'size': 0, 'mode': 0, 'sha256': hashlib.sha256(token).hexdigest()}
    log.unlink()
    journal = Journal(log)
    for row in rows:
        data = row['data']
        kind = row['type']
        if kind == 'COMMIT_INTENT':
            for op in data['operations']:
                op.pop('seal', None)
                op.pop('sealed_image', None)
        if kind == 'TXN_COMMITTED':
            if pending:
                break
            data = {'written': {'root/locked': opaque}, 'sealed_directories': ['root/locked']}
        journal.append(row['txn'], kind, data)

    original_log = log.read_bytes()
    command = 'recover' if pending else 'rollback'
    home = ['--home', str(tmp_path)]
    try:
        assert main([command, *home]) == (6 if pending else 3)
        output = capsys.readouterr().err
        assert 'legacy sealed directory' in output
        assert ('recover --rollback' if pending else 'rollback --force') in output
        if pending:
            assert '; run recover.' not in output
        after = locked.stat()
        assert (stat.S_IMODE(after.st_mode), after.st_ino, after.st_mtime_ns, after.st_ctime_ns) == (
            0, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
        assert log.read_bytes() == original_log
        if pending:
            assert main(['recover', *home, '--rollback']) == 0
            assert not locked.exists()
        else:
            assert main(['recover', *home]) == 0
            assert main(['rollback', *home, '--force']) == 0
            assert not locked.exists()
    finally:
        if locked.exists():
            locked.chmod(0o700)
