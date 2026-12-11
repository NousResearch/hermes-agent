"""Exercise the installed module and the in-process CLI against disposable installations."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from harness import stage
from toy_cli import TOY, chain

from hermes_upgrade import cli, migrations
from hermes_upgrade.engine.lock import installation_lock
from hermes_upgrade.preflight import capabilities, space


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(migrations, 'MIGRATIONS', chain())
    path = tmp_path / 'root'
    for home in [path, path / 'profiles/work']:
        home.mkdir(parents=True)
        (home / 'config.yaml').write_text('_config_version: 33\n')
        (home / 'counter').write_bytes(b'0')
    return path


@pytest.fixture
def invoke(capsys, root):
    def call(command, *args, code=0, home=root):
        argv = [command, '--home', str(home), *args]
        if command in ('plan', 'run') and '--to' not in args:
            argv += ['--to', '0.20.2']
        actual = cli.main(argv, coverage=TOY.coverage)
        out, err = capsys.readouterr()
        assert actual == code, (out, err)
        if '--json' in argv:
            assert not err
            events = [json.loads(line) for line in out.splitlines()]
            if code:
                assert events[-1]['exit_code'] == code
            if command == 'run':
                return events
            assert len(events) == 1
            return events[0]
        assert 'Traceback' not in err
        if code:
            assert err
            return err
        assert not err
        return out
    return call


def test_upgrade(invoke, root):
    original = tree(root, data_only=True)
    before = tree(root)
    plan = invoke('plan', '--json')
    assert [m['steps'] for m in plan['migrations']] == [2, 2]
    assert plan['migrations'][0]['needed'] == [['root', 'counter'], ['profile:work', 'counter']]
    assert tree(root) == before
    assert '0.20.0 → 0.20.1: 2 steps (2 needed)' in invoke('plan')
    out = invoke('run', '--no-color')
    assert '[migration 1/2] 0.20.0 → 0.20.1  (0 done, 1 left after this one)' in out
    assert '  [step 2/2] counter (profile: work)  63%' in out
    assert '  committing 2 paths\n[migration 2/2] done' in out
    assert 'completed 2/2 migrations' in out and 'profile:work: files: refresh' in out
    assert 'network: sync' in out and 'finalize' in out and 'rollback' in out
    assert (root / 'counter').read_bytes() == (root / 'profiles/work/counter').read_bytes() == b'2'
    updated = tree(root)
    assert 'Nothing to do' in invoke('run')
    assert 'network: sync' in invoke('run')
    assert 'Retained baseline: 2 bytes' in invoke('status')
    assert len(invoke('status', '--json')['committed']) == 2
    assert tree(root) == updated
    assert invoke('rollback', '--json')['outcome'] == 'rolled-back'
    assert tree(root, data_only=True) == original


def test_json_and_finalize(invoke, root):
    events = invoke('run', '--json')
    first = next(e for e in events if e['event'] == 'step_started')
    assert (first['steps_done'], first['steps_left']) == (0, 1)
    assert next(e for e in events if e['event'] == 'run_finished')['owed']
    assert events[-1]['backups']
    assert invoke('finalize', '--json')['outcome'] == 'finalized'
    assert not list((root / '.upgrade').glob('txn-*/backup'))
    assert not invoke('status', '--json')['committed']
    assert 'No retained baseline' in invoke('rollback', code=3)


def test_force_rollback(invoke, root):
    invoke('run')
    (root / 'counter').write_text('8')
    assert '--force' in invoke('rollback', code=3)
    assert (root / 'counter').read_text() == '8'
    assert 'restored' in invoke('rollback', '--force')
    assert (root / 'counter').read_text() == '0'


def crash(root, **env):
    process = subprocess.run([sys.executable, str(Path(__file__).with_name('toy_cli.py')), 'run',
                              '--home', str(root), '--to', '0.20.2'], env=os.environ | env,
                             capture_output=True, check=False)
    assert process.returncode == 70, process


@pytest.mark.parametrize('action', ['recover', 'undo', 'run', 'rollback', 'finalize'])
def test_crash(invoke, root, action):
    before = tree(root, data_only=True)
    crash(root, HERMES_UPGRADE_CRASH_IN_OP='0')
    interrupted = tree(root)
    assert invoke('status', '--json')['pending']
    assert 'recover' in invoke('plan', '--json', code=6)['error']
    assert tree(root) == interrupted
    if action == 'undo':
        assert 'rolled-back' in invoke('recover', '--rollback')
    elif action == 'recover':
        result = invoke('recover', '--json')
        assert result['outcome'] == 'completed' and result['owed']
    else:
        assert 'completed' in invoke(action)
    assert not invoke('status', '--json')['pending']
    if action in ('undo', 'rollback'):
        assert tree(root, data_only=True) == before
    else:
        assert (root / 'counter').read_text() == ('2' if action == 'run' else '1')


def test_crash_before_commit(invoke, root):
    crash(root, HERMES_UPGRADE_CRASH_AFTER='2')
    assert invoke('recover', '--json')['outcome'] == 'rolled-back'
    assert (root / 'counter').read_text() == '0'


def test_refusals(invoke, root, monkeypatch):
    assert str(root) in invoke('status', home=root / 'profiles/work', code=3)
    assert 'directory' in invoke('run', home=root / 'absent', code=3)
    assert '--help' in invoke('plan', '--force-older-data', code=2)
    invoke('plan', '--from', '0.22.1', '--to', '0.22.2', '--json', code=2)
    invoke('run', '--from', 'v1.0.3', code=2)
    assert 'conflict' in invoke('run', '--from', '0.20.1', code=3)
    with installation_lock(root):
        assert 'lock' in invoke('run', '--assume-stopped', code=3)
    monkeypatch.setattr(capabilities, '_probe', lambda name: False)
    monkeypatch.setattr(space, '_free', lambda path: 0)
    (root / 'gateway.pid').write_text('invalid')
    err = invoke('run', code=3)
    assert '--assume-stopped' in err and 'gateway.pid' in err
    assert 'fts5' in err and 'insufficient-space' in err
    assert 'gateway.pid' not in invoke('run', '--assume-stopped', code=3)
    assert not (root / '.upgrade/journal.jsonl').exists()


def test_floor(invoke, root):
    config = root / 'profiles/work/config.yaml'
    config.write_text('_config_version: 58')
    assert 'too-new' in invoke('run', '--force-older-data', code=3)
    config.write_text('_config_version: 32')
    assert '--force-older-data' in invoke('run', code=3)
    assert invoke('plan', '--json')['below_floor'] == [['profile:work', 'config.yaml']]
    assert 'config.yaml' in invoke('run', '--force-older-data')


def test_late_missing_pass_prevents_earlier_commit(invoke, root, monkeypatch):
    # The first migration is complete, the second is the real, unimplemented target.
    actual = cli.registry.coverage()
    second = actual['0.20.2']
    if not second.missing_passes:
        pytest.skip('the real second target is now implemented')
    original_coverage = TOY.coverage()
    monkeypatch.setattr(TOY, 'coverage', lambda: {**original_coverage, '0.20.2': second})
    monkeypatch.setattr(migrations, 'MIGRATIONS', tuple(
        replace(m, steps=cli.registry.steps(m.target)) if m.target == '0.20.2' else m
        for m in migrations.MIGRATIONS
    ))
    before = tree(root)
    assert f'0.20.1 → 0.20.2: {len(second.missing_passes)} passes missing' in invoke('run', code=5)
    assert tree(root) == before


def test_era_gate(invoke, root, monkeypatch):
    (root / 'config.yaml').write_text('_config_version: 37')
    first = next(m for m in migrations.MIGRATIONS if m.target == '0.20.1')
    step = replace(first.steps[0], datum='config.yaml')
    monkeypatch.setattr(migrations, 'MIGRATIONS', tuple(
        replace(m, steps=(step,)) if m == first else m for m in migrations.MIGRATIONS
    ))
    first_item = invoke('plan', '--json')['migrations'][0]
    assert first_item['needed'] == [['profile:work', 'counter']]
    assert first_item['needed_count'] == 1
    assert '  [step 1/2] skipped (nothing to do)' in invoke('run')


def test_failed_step_keeps_previous_commit(invoke, root, monkeypatch):
    def fail(ctx):
        ctx.home.write_text('counter', '99')
        raise ValueError('bad step')

    def modified(m):
        return replace(m, steps=(replace(m.steps[0], apply=fail),)) if m.target == '0.20.2' else m

    monkeypatch.setattr(migrations, 'MIGRATIONS', tuple(map(modified, migrations.MIGRATIONS)))
    assert 'rolled back' in invoke('run', code=1)
    assert (root / 'counter').read_bytes() == b'1'
    assert invoke('status', '--json')['committed'] == [['0.20.0', '0.20.1']]


def test_internal_and_access_errors(invoke, root, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError('unexpected error')

    with monkeypatch.context() as patch:
        patch.setattr(cli, 'detect', fail)
        assert 'unexpected error' in invoke('plan', '--json', code=7)['error']
    monkeypatch.setattr(os, 'access', lambda path, mode: path != root)
    assert 'not-writable' in invoke('run', code=3)


def test_non_home_and_no_evidence(invoke, root):
    empty = root / 'empty'
    empty.mkdir()
    for cmd in ('plan', 'run', 'status', 'recover', 'finalize', 'rollback'):
        invoke(cmd, home=empty, code=3)
    assert not list(empty.iterdir())
    (empty / '.env').write_text('UNRELATED=true')
    invoke('finalize', home=empty, code=3)
    assert not (empty / '.upgrade').exists()
    (empty / 'config.yaml').write_text('_config_version: 31')
    assert 'no-evidence' in invoke('run', '--force-older-data', home=empty, code=3)


def test_skipped_steps_still_report_notices(invoke, root):
    invoke('run')
    events = invoke('run', '--from', '0.20.0', '--json')
    assert all(e['skipped'] for e in events if e['event'] == 'step_finished')
    owed = next(e['owed'] for e in events if e['event'] == 'run_finished')
    assert len(owed) == 4 and all(item['kind'] == 'network' for item in owed)


def test_corruption(invoke, root):
    invoke('run')
    journal = root / '.upgrade/journal.jsonl'
    journal.write_bytes(b'bad\n' + journal.read_bytes())
    before = tree(root)
    assert 'journal' in invoke('recover', code=4)
    assert tree(root) == before


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for key in ('HOME', 'USERPROFILE', 'LOCALAPPDATA', 'TMPDIR', 'TEMP', 'TMP',
                'HERMES_GATEWAY_LOCK_DIR', 'XDG_STATE_HOME'):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path / 'unused'))
    for key in ('HERMES_DATA_DIR_SUFFIX', 'HERMES_UPGRADE_CRASH_AFTER', 'HERMES_UPGRADE_CRASH_IN_OP'):
        monkeypatch.delenv(key, raising=False)


def tree(root, *, data_only=False):
    result = {}
    for p in (root, *root.rglob('*')):
        rel = p.relative_to(root)
        if data_only and rel.parts[:1] == ('.upgrade',):
            continue
        content = p.read_bytes() if p.is_file() else None
        # A temporary create and remove changes the parent directory's mtime.
        result[rel] = content if data_only else (content, p.lstat().st_mode, p.lstat().st_mtime_ns)
    return result


def module(root, *args, code=0):
    result = subprocess.run([sys.executable, '-W', 'error::DeprecationWarning', '-m', 'hermes_upgrade',
                             *args, '--home', str(root)], capture_output=True, text=True, check=False)
    assert result.returncode == code, result
    assert not result.stderr
    return json.loads(result.stdout)


def test_golden(tmp_path):
    root = stage('0.20.0', '0.20.0', tmp_path / 'stage')
    before = tree(root)
    plan = module(root, 'plan', '--json')
    assert plan['floor'] and plan['data'] and plan['migrations'][-1]['target'] == '1.0.2'
    assert plan['problems'][-1]['code'] == 'incomplete'
    assert tree(root) == before
    assert module(root, 'status', '--json')['baseline_size'] == 0
    assert tree(root) == before
    refusal = module(root, 'run', '--assume-stopped', '--json', code=5)
    assert refusal['problems'] == [plan['problems'][-1]]
    assert tree(root) == before
