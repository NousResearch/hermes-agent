"""Exercise the installed module and the in-process CLI against disposable installations."""

import io
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing, contextmanager, redirect_stdout
from dataclasses import fields, replace
from pathlib import Path

import pytest
from harness import stage
from toy_cli import TOY, chain

from hermes_upgrade import cli, migrations
from hermes_upgrade.engine.api import CommitAccessError, External, Migration, Notice, Owed, Step
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.lock import installation_lock
from hermes_upgrade.engine.staging import Overlay
from hermes_upgrade.passes.api import Coverage
from hermes_upgrade.preflight import capabilities, space

# Engine item H1: the engine tags every notice row with its notice id, and the report then keeps
# one row per home and id for the invocation. Without it nothing identifies a row.
ENGINE_NOTICE_IDS = 'id' in {field.name for field in fields(Owed)}


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_GATEWAY_LOCK_DIR', str(tmp_path / 'locks'))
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
        if code and code != 8:
            assert err
            return err
        assert not err
        return out.replace('\r\n', '\n')

    return call


def test_insecure_workspace_is_refused_before_migration(invoke, root):
    workspace = root / '.upgrade'
    workspace.mkdir(mode=0o755)
    workspace.chmod(0o755)
    if os.name == 'nt' or not workspace.stat().st_mode & 0o077:
        pytest.skip('requires group or other mode bits')
    error = invoke('run', code=3)
    assert f'not a private upgrade directory: {workspace}' in error
    assert 'rolled back' not in error
    assert not list(workspace.iterdir())


def test_unusable_commit_directory_rolls_back_migration(invoke, root, monkeypatch):
    def blocked(overlay):
        raise CommitAccessError(f'cannot use commit directory: {root / "blocked"}')

    monkeypatch.setattr(Overlay, 'check_commit_access', blocked)
    error = invoke('run', code=1)
    assert f'rolled back: cannot use commit directory: {root / "blocked"}; earlier commits remain.' in error
    assert (root / 'counter').read_bytes() == b'0'


def test_fail_pair_reports_the_first_cause(invoke, root, monkeypatch):
    def fail(ctx):
        ctx.home.write_bytes('counter', b'never published')
        ctx.fail_pair('pair cause')
        ctx.fail_pair('secondary note')

    first, *rest = chain()
    monkeypatch.setattr(migrations, 'MIGRATIONS', (
        replace(first, steps=(replace(first.steps[0], apply=fail),)), *rest,
    ))
    error = invoke('run', code=1)
    assert '0.20.0__0.20.1 rolled back: pair cause; earlier commits remain.' in error
    assert 'secondary note' not in error
    assert (root / 'counter').read_bytes() == b'0'


def test_upgrade(invoke, root):
    original = tree(root, data_only=True)
    before = tree(root)
    plan = invoke('plan', '--json')
    assert [m['steps'] for m in plan['migrations']] == [2, 2]
    assert plan['migrations'][0]['needed'] == [['root', 'counter'], ['profile:work', 'counter']]
    assert tree(root) == before
    assert '0.20.0 → 0.20.1: 2 steps (2 needed, 0 not-needed, 0 level, 0 held)' in invoke('plan')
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
    locations = invoke('status', '--json')['backup_locations']
    result = invoke('rollback', '--json')
    assert result['outcome'] == 'rolled-back' and result['backup_locations'] == locations
    assert tree(root, data_only=True) == original


@pytest.mark.parametrize('relative', ['state.db', 'profiles/work/state.db'])
@pytest.mark.parametrize('force', [False, True])
def test_ambiguous_state_stamp_refusal(invoke, root, capsys, relative, force):
    store = root / relative
    # v2026.8.3 hermes_state_common.py:155: there is no singleton constraint.
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.executescript('CREATE TABLE schema_version(version INTEGER NOT NULL);'
                         'INSERT INTO schema_version VALUES (33), (35);')
    message = 'Disagreeing version stamps; store held.'
    assert cli.main(['plan', '--home', str(root), '--to', '0.20.2'], coverage=TOY.coverage) == 3
    out = capsys.readouterr().out
    assert message in out and str(store) in out
    plan = invoke('plan', '--json', code=3)
    assert not plan['allowed'] and not plan['migrations']
    assert any(p['code'] == 'ambiguous-stamp' and p['message'] == message
               and str(store) in p['paths'] for p in plan['problems'])
    args = ['--force-older-data'] if force else []
    refusal = invoke('run', *args, code=3)
    assert message in refusal and str(store) in refusal
    assert (root / 'counter').read_bytes() == b'0'
    assert not (root / '.upgrade').exists()


def test_ambiguous_stamp_is_recognized_without_a_release_floor(invoke, root):
    for config in root.rglob('config.yaml'):
        config.unlink()
    with closing(sqlite3.connect(root / 'state.db', autocommit=True)) as db:
        db.executescript('CREATE TABLE schema_version(version INTEGER NOT NULL);'
                         'INSERT INTO schema_version VALUES (33), (35);')
    plan = invoke('plan', '--json', code=3)
    assert plan['no_evidence'] and not plan['allowed']
    assert {problem['code'] for problem in plan['problems']} >= {'ambiguous-stamp', 'no-evidence'}


def test_refusal_precedes_session_even_with_complete_state_writer(root, capsys, monkeypatch):
    with closing(sqlite3.connect(root / 'state.db', autocommit=True)) as db:
        db.executescript('CREATE TABLE schema_version(version integer);'
                         'INSERT INTO schema_version VALUES (25), (36);')
    before = tree(root)
    calls = []

    def needed(ctx):
        calls.append('needed')
        return True

    def apply(ctx):
        ctx.home.store('state.db').execute('UPDATE schema_version SET version=25')

    writer = Step('toy', 'toy', 'each-home', needed, apply, datum='state.db')
    migration = Migration('0.20.0', '0.20.1', (writer,))
    monkeypatch.setattr(migrations, 'MIGRATIONS', (migration, *migrations.MIGRATIONS[1:]))
    args = ['--home', str(root), '--from', '0.20.0', '--to', '0.20.1']

    def coverage():
        return {'0.20.1': Coverage(('toy',), (), (), ())}

    assert cli.main(['plan', *args], coverage=coverage) == 3
    assert not calls
    capsys.readouterr()

    def unexpected_session(*args, **kwargs):
        pytest.fail('ambiguous data reached session creation')

    monkeypatch.setattr(cli.runner, 'session', unexpected_session)
    assert cli.main(['plan', *args], coverage=coverage) == 3
    assert 'Disagreeing version stamps' in capsys.readouterr().out
    assert cli.main(['run', *args, '--force-older-data', '--assume-stopped'], coverage=coverage) == 3
    assert 'Disagreeing version stamps' in capsys.readouterr().err
    assert tree(root) == before


@pytest.mark.parametrize('relative', ['state.db', 'profiles/work/state.db'])
def test_stamped_store_unknown_objects_are_plan_information(invoke, root, relative):
    store = root / relative
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.executescript('CREATE TABLE schema_version(version integer);'
                         'INSERT INTO schema_version VALUES (25); CREATE TABLE local_notes(body);')
    message = f"unrecognised objects in {store}: 'local_notes'; not used as version evidence"
    assert message in invoke('plan')
    plan = invoke('plan', '--json')
    assert message in plan['information'] and plan['allowed']


@pytest.mark.parametrize('relative', ['state.db', 'profiles/work/state.db'])
@pytest.mark.parametrize(('command', 'force'), [('plan', False), ('run', False), ('run', True)])
@pytest.mark.parametrize('json_mode', [False, True])
def test_unstamped_store_unknown_objects_refused(root, capsys, relative, force, command, json_mode):
    store = root / relative
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.executescript('CREATE TABLE schema_version(version integer); CREATE TABLE local_notes(body);')
    args = [command, '--home', str(root), '--to', '0.20.2']
    if force:
        args.append('--force-older-data')
    if json_mode:
        args.append('--json')
    before = tree(root)
    assert cli.main(args, coverage=TOY.coverage) == 3
    out, err = capsys.readouterr()
    if json_mode:
        assert not err
        result = json.loads(out.splitlines()[-1])
        assert result['exit_code'] == 3
        problems = [problem for problem in result['problems'] if problem['code'] == 'unrecognised']
        assert [p['paths'] for p in problems] == [[str(store)]]
    else:
        assert (out + err).count(str(store)) == 1
    assert (out + err).count('local_notes') == (2 if json_mode and command == 'plan' else 1)
    assert tree(root) == before


def test_json_and_finalize(invoke, root):
    events = invoke('run', '--json')
    first = next(e for e in events if e['event'] == 'step_started')
    assert (first['steps_done'], first['steps_left']) == (0, 1)
    assert next(e for e in events if e['event'] == 'run_finished')['owed']
    assert events[-1]['backups']
    assert events[-1]['complete'] and events[-1]['notices']
    locations = invoke('status', '--json')['backup_locations']
    assert locations and all(Path(name).exists() for name in locations)
    assert locations[0] in invoke('status')
    result = invoke('finalize', '--json')
    assert result['outcome'] == 'finalized' and result['backup_locations'] == locations
    assert not any(Path(name).exists() for name in locations)
    assert not list((root / '.upgrade').glob('txn-*/backup'))
    assert not invoke('status', '--json')['committed']
    assert 'No retained baseline' in invoke('rollback', code=3)


@pytest.mark.parametrize('machine', [False, True])
def test_external_plan_status_and_rollback(invoke, root, tmp_path, monkeypatch, machine):
    marker = tmp_path / 'outside' / 'marker'
    alternate = tmp_path / 'prior'
    declaration = External('machine', 'Machine marker', lambda: (marker, alternate))
    monkeypatch.setattr(migrations, 'MIGRATIONS', chain(externals=(declaration,)))
    before = tree(tmp_path)
    opts = ('--json',) if machine else ()
    plan = invoke('plan', *opts)
    if machine:
        assert [m['externals'] for m in plan['migrations']] == [[{
            'id': 'machine', 'description': 'Machine marker', 'locations': [str(marker), str(alternate)],
        }]] * 2
    else:
        assert plan.count('External machine: Machine marker') == 2
        assert str(marker) in plan and str(alternate) in plan
    assert tree(tmp_path) == before
    marker.mkdir(parents=True)
    assert 'external-not-writable' in invoke('run', code=3)
    assert not list(marker.iterdir()) and (root / 'counter').read_bytes() == b'0'
    marker.rmdir()
    marker.parent.rmdir()
    invoke('run', '--assume-stopped')
    assert marker.read_bytes() == b'0.20.2'
    before = tree(tmp_path)
    info = invoke('status', *opts)
    assert (info['external_files'] == [str(marker)]) if machine else (str(marker) in info)
    assert tree(tmp_path) == before
    marker.write_bytes(b'foreign')
    result = invoke('rollback', *opts)
    if machine:
        assert result['skipped_externals'] == [str(marker)]
    else:
        assert f'External left unchanged: {marker}' in result
    assert marker.read_bytes() == b'foreign' and (root / 'counter').read_bytes() == b'0'


def test_recover_reports_skipped_external(invoke, root, tmp_path, monkeypatch):
    marker = tmp_path / 'marker'
    declaration = External('machine', 'Marker', lambda: (marker,))
    monkeypatch.setattr(migrations, 'MIGRATIONS', chain(externals=(declaration,)))
    invoke('run')
    marker.unlink()
    seq = len(Journal(root / '.upgrade' / 'journal.jsonl').records)
    result = subprocess.run(
        [sys.executable, '-m', 'hermes_upgrade', 'rollback', '--home', str(root)],
        env=os.environ | {'HERMES_UPGRADE_CRASH_AFTER': str(seq + 2)}, capture_output=True, check=False,
    )
    assert result.returncode == 70, result.stderr
    recovered = invoke('recover', '--json')
    assert recovered['outcome'] == 'rolled-back' and recovered['skipped_externals'] == [str(marker)]
    assert not marker.exists() and (root / 'counter').read_bytes() == b'0'


def test_force_rollback(invoke, root):
    invoke('run')
    (root / 'counter').write_text('8')
    assert '--force' in invoke('rollback', code=3)
    assert (root / 'counter').read_text() == '8'
    assert 'restored' in invoke('rollback', '--force')
    assert (root / 'counter').read_text() == '0'


def crash(root, **env):
    process = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name('toy_cli.py')),
            'run',
            '--home',
            str(root),
            '--to',
            '0.20.2',
        ],
        env=os.environ | env,
        capture_output=True,
        check=False,
    )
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


def test_run_rechecks_stamps_after_recovery(invoke, root):
    crash(root, HERMES_UPGRADE_CRASH_IN_OP='0')
    store = root / 'profiles/work/state.db'
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.executescript('CREATE TABLE schema_version(version integer);'
                         'INSERT INTO schema_version VALUES (25), (35);')
    before = store.read_bytes()
    events = invoke('run', '--json', '--force-older-data', code=3)
    assert [event['event'] for event in events] == ['recovered', 'error']
    assert events[0]['outcome'] == 'completed'
    assert any(p['code'] == 'ambiguous-stamp' and p['paths'] == [str(store)]
               for p in events[1]['problems'])
    assert (root / 'counter').read_bytes() == b'1'  # Recovery only; the next pair did not run.
    assert store.read_bytes() == before
    assert not invoke('status', '--json')['pending']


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


@pytest.mark.parametrize(
    'options', [(), ('--from', '0.20.0', '--to', '0.20.2'), ('--from', '0.20.1', '--to', '0.20.2')]
)
def test_late_missing_pass_prevents_earlier_commit(invoke, root, monkeypatch, options):
    # The first migration is complete, the second is the real, unimplemented target.
    actual = cli.registry.coverage()
    second = actual['0.20.2']
    if not second.missing_passes:
        pytest.skip('the real second target is now implemented')
    original_coverage = TOY.coverage()
    monkeypatch.setattr(TOY, 'coverage', lambda: {**original_coverage, '0.20.2': second})
    monkeypatch.setattr(
        migrations,
        'MIGRATIONS',
        tuple(
            replace(m, steps=cli.registry.steps(m.target)) if m.target == '0.20.2' else m
            for m in migrations.MIGRATIONS
        ),
    )
    if options:
        # The first migration's only unit in each home is skipped by level.
        for path in (root, root / 'profiles/work'):
            (path / 'config.yaml').write_text('_config_version: 37')
        first = migrations.MIGRATIONS[0]
        step = replace(first.steps[0], datum='config.yaml')
        monkeypatch.setattr(
            migrations, 'MIGRATIONS', (replace(first, steps=(step,)), *migrations.MIGRATIONS[1:])
        )
        if options[1] == '0.20.0':
            assert invoke('plan', *options, '--json')['migrations'][0]['counts']['level'] == 2
    before = tree(root)
    err = invoke('run', *options, code=5)
    assert f'0.20.1 → 0.20.2: {len(second.missing_passes)} passes missing' in err
    assert tree(root) == before


def test_era_gate(invoke, root, monkeypatch):
    (root / 'config.yaml').write_text('_config_version: 37')
    first = next(m for m in migrations.MIGRATIONS if m.target == '0.20.1')
    step = replace(first.steps[0], datum='config.yaml')
    monkeypatch.setattr(
        migrations,
        'MIGRATIONS',
        tuple(replace(m, steps=(step,)) if m == first else m for m in migrations.MIGRATIONS),
    )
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
    assert '0.20.1__0.20.2 rolled back: bad step' in invoke('run', code=1)
    assert (root / 'counter').read_bytes() == b'1'
    assert invoke('status', '--json')['committed'] == [['0.20.0', '0.20.1']]


def test_internal_and_access_errors(invoke, root, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError('unexpected error')

    with monkeypatch.context() as patch:
        patch.setattr(cli, 'detect', fail)
        assert 'unexpected error' in invoke('plan', '--json', code=7)['error']
    monkeypatch.setattr(os, 'access', lambda path, mode: path != root / '.upgrade/lock')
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


def test_explicit_report_ids_do_not_collapse_same_text_or_unidentified_entries():
    from dataclasses import dataclass

    from hermes_upgrade.engine.api import Owed

    @dataclass(frozen=True, slots=True)
    class IdentifiedOwed(Owed):
        id: str | None = None

    first, second = '0.20.0__0.20.1', '0.20.1__0.20.2'
    old = IdentifiedOwed(first, 'root', 'damaged', 'same', 'C52')
    other = IdentifiedOwed(first, 'root', 'damaged', 'same', 'C58')
    profile = IdentifiedOwed(first, 'profile:work', 'damaged', 'same', 'C52')
    untagged = IdentifiedOwed(second, 'root', 'damaged', 'same')
    repeated = IdentifiedOwed(second, 'root', 'damaged', 'changed wording', 'C52')
    assert cli._invocation_owed((old, other, profile, repeated, untagged, untagged)) == (
        old, other, profile, untagged, untagged,
    )


def test_report_keeps_one_row_per_identified_member():
    from dataclasses import dataclass

    @dataclass(frozen=True, slots=True)
    class MemberOwed(Owed):
        id: str | None = None
        identity: tuple[str, str, str] | None = None

    first, second = '0.20.0__0.20.1', '0.20.1__0.20.2'
    rows = [
        MemberOwed(pair, 'root', '(b)', 'same', id='K10', identity=('K10', 'root', member))
        for pair in (first, second) for member in ('boards/a.db', 'boards/b.db')
    ]
    whole_home = MemberOwed(second, 'root', '(b)', 'same', id='K10')
    assert cli._invocation_owed((*rows, whole_home, whole_home)) == (*rows[:2], whole_home)


def test_repeated_notice_coalesces_across_pairs_only_by_engine_id(root, capsys, monkeypatch):
    start, *targets = ('0.20.0', '0.20.1', '0.20.2', '0.20.3')
    message = 'Unresolved path has not been migrated.'
    notice = Notice('persistent-path', 'each-home', 'damaged', message, applies=lambda home: True)
    from hermes_upgrade.passes.plan import NOTICES as notice_rows

    row = ('C52', 'counter', targets[0], targets[-1], notice.kind, message)
    monkeypatch.setitem(notice_rows, notice.id, row)
    # The same notice fires on each pair while unrelated staged work advances.
    def apply(ctx):
        ctx.home.write_text('counter', ctx.target)

    writer = Step('counter', 'counter', 'each-home', lambda ctx: True, apply)
    pairs = list(zip((start, *targets[:-1]), targets, strict=True))
    monkeypatch.setattr(migrations, 'MIGRATIONS', tuple(
        Migration(source, target, (writer,), notices=(notice,)) for source, target in pairs
    ))
    def coverage():
        return {target: Coverage(('counter',), (), (), ()) for target in targets}

    assert cli.main(['run', '--home', str(root), '--to', targets[-1], '--json'], coverage=coverage) == 8
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    finished = next(event for event in events if event['event'] == 'run_finished')
    # Text never identifies a row: only an id carried by the engine coalesces, first pair kept.
    kept = pairs[:1] if ENGINE_NOTICE_IDS else pairs
    expected = [{'migration': f'{source}__{target}', 'home': home, 'kind': 'damaged', 'message': message}
                for source, target in kept for home in ('root', 'profile:work')]

    def plain(rows):
        return [{key: row[key] for key in ('migration', 'home', 'kind', 'message')} for row in rows]

    assert plain(finished['owed']) == plain(events[-1]['damaged']) == expected
    assert {row.get('id') for row in finished['owed']} == {notice.id if ENGINE_NOTICE_IDS else None}
    journal = [json.loads(line) for line in (root / '.upgrade/journal.jsonl').read_text().splitlines()]
    intents = [record['data']['owed'] for record in journal if record['type'] == 'COMMIT_INTENT']
    assert [len(entries) for entries in intents] == [2, 2, 2]
    assert [entries[0]['migration'] for entries in intents] == [f'{src}__{dst}' for src, dst in pairs]


def test_skipped_steps_still_report_notices(invoke, root):
    invoke('run')
    events = invoke('run', '--from', '0.20.0', '--json')
    assert all(e['skipped'] for e in events if e['event'] == 'step_finished')
    owed = next(e['owed'] for e in events if e['event'] == 'run_finished')
    # Two pairs and two homes; with engine notice ids the invocation keeps one row per home.
    assert len(owed) == (2 if ENGINE_NOTICE_IDS else 4) and all(item['kind'] == 'network' for item in owed)


def test_corruption(invoke, root):
    invoke('run')
    journal = root / '.upgrade/journal.jsonl'
    journal.write_bytes(b'bad\n' + journal.read_bytes())
    before = tree(root)
    assert 'journal' in invoke('recover', code=4)
    assert tree(root) == before


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for key in (
        'HOME',
        'USERPROFILE',
        'LOCALAPPDATA',
        'TMPDIR',
        'TEMP',
        'TMP',
        'HERMES_GATEWAY_LOCK_DIR',
        'XDG_STATE_HOME',
    ):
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
    result = subprocess.run(
        [
            sys.executable,
            '-W',
            'error::DeprecationWarning',
            '-m',
            'hermes_upgrade',
            *args,
            '--home',
            str(root),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == code, result
    assert not result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize('encoding', ['cp1252', 'ascii'])
def test_legacy_console(root, encoding):
    with io.TextIOWrapper(io.BytesIO(), encoding=encoding, newline='\r\n') as stream, redirect_stdout(stream):
        for command in ('plan', 'run'):
            assert cli.main([command, '--home', str(root), '--to', '0.20.2'], coverage=TOY.coverage) == 0
        stream.flush()
        lines = stream.buffer.getvalue().decode(encoding).splitlines()
    assert any('0.20.0 -> 0.20.1: 2 steps' in line for line in lines)
    assert any('[migration 1/2] 0.20.0 -> 0.20.1' in line for line in lines)


def test_read_only_wal(invoke, root, tmp_path, monkeypatch):
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    # Copy a live writer's committed but not checkpointed WAL. No writer remains on the test tree.
    src = tmp_path / 'original'
    with closing(sqlite3.connect(src, autocommit=True)) as db:
        db.execute('pragma journal_mode=wal')
        db.execute('create table schema_version(version integer)')
        db.execute('insert into schema_version values(25)')
        for suffix in ('', '-wal'):
            (root / ('state.db' + suffix)).write_bytes(Path(f'{src}{suffix}').read_bytes())
    before = tree(root)
    assert 'outside' in invoke('plan', '--tmp-dir', str(root), code=3)
    seen = []
    original = sqlite3.connect

    def connect(database, *args, **kwargs):
        if isinstance(database, Path):
            seen.append(database)
        return original(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, 'connect', connect)
    for cmd in ('plan', 'status'):
        seen.clear()
        invoke(cmd, '--tmp-dir', str(scratch), '--json')
        assert seen and all(p.is_relative_to(scratch) for p in seen)
        assert tree(root) == before
        assert not list(scratch.iterdir())


@pytest.mark.parametrize('damaged,held', [(True, False), (False, True), (True, True)])
def test_left_behind(invoke, root, damaged, held):
    profile = root / 'profiles/work'
    if held:
        (profile / 'config.yaml').write_bytes(b'[')
    if damaged:
        (root / 'broken.json').write_bytes(b'{')
    before = tree(profile)
    plan = invoke('plan', '--json')
    for item in plan['migrations']:
        assert item['counts'] == {'needed': 1 if held else 2, 'not-needed': 0, 'level': 0, 'held': int(held)}
        assert item['held'] == (['profile:work'] if held else [])
    assert 'lower bounds' in invoke('plan')
    out = invoke('run', code=8)
    assert 'NOTICES' in out and ('HELD' in out) == held and ('DAMAGED' in out) == damaged
    if held:
        assert tree(profile) == before
        assert 'still at its old release' in out and 'config.yaml' in out and 'run again' in out
    if damaged:
        assert 'broken.json' in out and (root / 'broken.json').read_bytes() == b'{'
    assert (root / 'counter').read_bytes() == b'2'
    invoke('rollback')
    summary = invoke('run', '--json', code=8)[-1]
    assert summary['complete'] is False and summary['notices']
    assert bool(summary['damaged']) == damaged and bool(summary['held']) == held
    if held:
        assert 'config.yaml' in summary['held'][0]['message']
        assert 'run again' in summary['held'][0]['action']


def test_root_held(invoke, root):
    (root / 'config.yaml').write_bytes(b'[')
    for cmd in ('plan', 'run'):
        assert 'cannot upgrade root: config.yaml: invalid YAML' in invoke(cmd, code=3)
    assert (root / 'counter').read_bytes() == b'0'


def test_session_and_recheck(invoke, root, monkeypatch):
    original = cli.runner.session
    modes = []

    @contextmanager
    def opening(installation, *, create, probe_dir):
        modes.append(create)
        with original(installation, create=create, probe_dir=probe_dir) as session:
            if create and len(modes) == 3:
                # State changed after the pristine look; do not use that stale evidence.
                (root / 'config.yaml').write_text('_config_version: 99')
            yield session

    monkeypatch.setattr(cli.runner, 'session', opening)
    invoke('plan')
    invoke('status')
    assert 'too-new' in invoke('run', code=3)
    assert (root / 'counter').read_bytes() == b'0'
    (root / 'config.yaml').write_text('_config_version: 33')
    for cmd in ('run', 'recover', 'rollback', 'run', 'finalize'):
        invoke(cmd)
    assert modes == [False, False, True, True, True, True, True, True]


def test_recovery_before_replanning(invoke, root):
    (root / 'profiles/work/config.yaml').write_bytes(b'[')
    crash(root, HERMES_UPGRADE_CRASH_IN_OP='0')
    result = invoke('recover', '--json', code=8)
    assert result['held'][0]['home'] == 'profile:work' and not result['complete']
    assert (root / 'profiles/work/counter').read_bytes() == b'0'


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
