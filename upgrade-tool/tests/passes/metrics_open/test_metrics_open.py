import json
import os
import sqlite3
import stat
from contextlib import closing
from dataclasses import replace
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import txn
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.journal import InstallationJournal
from hermes_upgrade.engine.runner import RecoveryRequiredError, recover, rollback, run
from hermes_upgrade.lib import envfile
from hermes_upgrade.passes import launch, metrics_open, plan, registry

PASS = "metrics-open"
DATUM = "telemetry/shared_metrics/metrics.sqlite3"
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)


def execute(root, target):
    s = RELEASES[RELEASES.index(target) - 1]
    (step,) = [step for step in registry.migration(s, target).steps if step.id == PASS]
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(installation, [Migration(s, target, (step,))], reporter=reporter,
                 evidence=detect(installation))
    return reporter.step_finished.call_args.kwargs["skipped"], result.owed


def image(path):
    return path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns


# A gateway-authored routing mirror is launch evidence for the shared scope reader (gateway.md
# "Launch premise"); a delivery ledger is not: recovery can declare it while copying salvage
# (v1.0.2:persistence/sqlite/admin/_recovery.py:33-41,1246-1255).
ROUTE = {'session_key': 'agent:main:local', 'session_id': 'session-1',
         'created_at': '2026-07-31T00:00:00+00:00', 'updated_at': '2026-07-31T00:00:00+00:00'}
# v1.0.2:persistence/sqlite/gateway/_delivery_ledger.py:35-50, verbatim.
LEDGER = """CREATE TABLE IF NOT EXISTS delivery_obligations (
            obligation_id TEXT PRIMARY KEY,
            session_key TEXT NOT NULL,
            platform TEXT NOT NULL,
            chat_id TEXT NOT NULL,
            thread_id TEXT,
            content TEXT NOT NULL,
            state TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            owner_pid INTEGER,
            owner_started_at INTEGER,
            last_error TEXT,
            adapter_profile TEXT
        )"""


def mirror(root):
    path = root / 'sessions/sessions.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'route': ROUTE}))


def recovered_ledger(root):
    # Shape copied by recovery output: the empty tagged table, no gateway-authored evidence.
    with closing(sqlite3.connect(root / 'state.db', isolation_level=None)) as db:
        db.execute(LEDGER)


def consent(root):
    (root / DATUM).parent.joinpath('pending_installs').mkdir(parents=True, exist_ok=True)
    (root / 'config.yaml').write_text('telemetry: {shared_metrics: {enabled: true, send: true}}')


def authored_env(monkeypatch):
    # Read only the fixture's .env layer as the launch home's authored environment (1.0.1+ veto),
    # as tests/passes/test_launch.py does.
    def environment(home, target, machine):
        if not home.is_file('.env'):
            return {}
        return {entry.name: entry.resolved for entry in envfile.bindings(home.read_bytes('.env'), target)
                if entry.resolved is not None}

    monkeypatch.setattr(launch, '_authored_env', environment)


def seed(root, stamp):
    p = root / DATUM
    p.parent.mkdir(parents=True)
    with closing(sqlite3.connect(p, isolation_level=None)) as db:
        db.executescript("""
            CREATE TABLE telemetry_state(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE counter_aggregates(period_start TEXT NOT NULL,metric_name TEXT NOT NULL,
                hermes_version TEXT NOT NULL,dimensions_json TEXT NOT NULL,value INTEGER NOT NULL,
                packaged_value INTEGER NOT NULL DEFAULT 0,extra BLOB,
                PRIMARY KEY(period_start,metric_name,hermes_version,dimensions_json));
            INSERT INTO counter_aggregates VALUES ('day','metric','v','{ }',9,4,x'3132');
        """)
        db.execute("INSERT INTO telemetry_state VALUES ('schema_version',?)", (stamp,))
    return p


@pytest.mark.parametrize("target", TARGETS)
def test_v1_counter_payload_and_stamp_settle_together(tmp_path, target):
    p = seed(tmp_path, "1")
    assert execute(tmp_path, target) == (False, ())
    with closing(sqlite3.connect(p)) as db:
        assert db.execute("SELECT * FROM counter_aggregates").fetchall() == [
            ('day', 'metric', 'v', 'unknown', 'unknown', 'unknown', '{ }', 9, 4),
        ]
        assert db.execute("SELECT value FROM telemetry_state").fetchall() == [('2',)]
        assert db.execute("SELECT name FROM sqlite_schema WHERE name LIKE '%_v1'").fetchall() == []
        later = RELEASES.index(target) >= RELEASES.index("0.21.1")
        outbox = {r[0] for r in db.execute("SELECT name FROM pragma_table_info('package_outbox')")}
        assert ('send_attempts' in outbox) == later
        assert len(outbox) == (13 if later else 6)
    before = image(p)
    assert execute(tmp_path, target) == (True, ())
    assert image(p) == before


def test_unknown_stamp_is_not_rewritten(tmp_path):
    p = seed(tmp_path, "suspicious")
    before = image(p)
    _, owed = execute(tmp_path, "1.0.2")
    assert len(owed) == 1 and owed[0].kind == "damaged"
    assert image(p) == before


@pytest.mark.parametrize('ddl', [
    'CREATE VIEW observer AS SELECT * FROM counter_aggregates',
    'CREATE TABLE dependent(day TEXT REFERENCES counter_aggregates(period_start))',
    'CREATE TRIGGER observer AFTER UPDATE ON telemetry_state BEGIN SELECT 1; END',
    'CREATE TRIGGER observer AFTER UPDATE ON counter_aggregates BEGIN SELECT 1; END',
])
def test_unselected_observable_carry_does_not_run(tmp_path, ddl):
    path = seed(tmp_path, '1')
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute(ddl)
    before = image(path)
    assert execute(tmp_path, '1.0.2') == (True, ())
    assert image(path) == before


# 1.0.0 needs no environment for the shared reader; 1.0.2 reads the fixture's authored .env.
PROVED = [('1.0.0', False), ('1.0.2', True)]


@pytest.mark.parametrize(('target', 'env'), PROVED)
def test_selected_stamp_matches_sqlite_with_user_column_and_trigger(tmp_path, monkeypatch, target, env):
    if env:
        authored_env(monkeypatch)
    path = seed(tmp_path, '1')
    mirror(tmp_path)
    consent(tmp_path)
    with closing(sqlite3.connect(':memory:')) as want:
        # Close the fixture connection before the run: Windows cannot rename an open file.
        with closing(sqlite3.connect(path, isolation_level=None)) as db:
            db.executescript('''
                ALTER TABLE telemetry_state ADD COLUMN extension TEXT DEFAULT 'keep';
                CREATE TABLE audit(value TEXT);
                CREATE TRIGGER observe_stamp AFTER UPDATE ON telemetry_state BEGIN
                    INSERT INTO audit VALUES (new.value);
                END;
            ''')
            db.backup(want)
        # v1.0.2:hermes_cli/observability/shared_metrics.py:578-582.
        stamp = ("INSERT INTO telemetry_state(key, value) VALUES ('schema_version', ?) "
                 "ON CONFLICT(key) DO UPDATE SET value = excluded.value")
        for _ in range(2):
            want.execute(stamp, ('2',))
            assert execute(tmp_path, target) == (False, ())
            with closing(sqlite3.connect(path)) as current:
                for table in ('telemetry_state', 'audit'):
                    assert current.execute(f'SELECT * FROM {table}').fetchall() == want.execute(
                        f'SELECT * FROM {table}',
                    ).fetchall()


@pytest.mark.parametrize(('target', 'env'), PROVED)
def test_recovery_shaped_ledger_does_not_select_the_observed_stamp(tmp_path, monkeypatch, target, env):
    # The same observer-bearing store with only a recovery-producible ledger stays untouched.
    if env:
        authored_env(monkeypatch)
    path = seed(tmp_path, '1')
    recovered_ledger(tmp_path)
    consent(tmp_path)
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute('CREATE TRIGGER observe_stamp AFTER UPDATE ON telemetry_state BEGIN SELECT 1; END')
    before = image(path)
    assert execute(tmp_path, target) == (True, ())
    assert image(path) == before


CASES = ['proved', 'ledger-only', 'bare', 'marker', 'stopped', 'disabled', 'invalid', 'no-send', 'no-pending']


@pytest.mark.parametrize(('target', 'env'), PROVED)
@pytest.mark.parametrize("case", CASES)
def test_idle_install_probe_opens_only_under_all_persisted_gates(tmp_path, monkeypatch, case, target, env):
    if env:
        authored_env(monkeypatch)
    if case != 'bare':
        state = 'stopped' if case == 'stopped' else 'running'
        (tmp_path / 'gateway_state.json').write_text(json.dumps({'desired_state': state}))
    if case == 'ledger-only':
        recovered_ledger(tmp_path)
    elif case not in ('bare', 'marker'):
        mirror(tmp_path)
    if case != 'no-pending':
        (tmp_path / DATUM).parent.joinpath('pending_installs').mkdir(parents=True)
    enabled = 'false' if case == 'disabled' else 'true'
    send = 'false' if case == 'no-send' else 'true'
    flags = f"enabled: {enabled}, send: {send}"
    text = 'broken: [' if case == 'invalid' else f'telemetry: {{shared_metrics: {{{flags}}}}}'
    (tmp_path / 'config.yaml').write_text(text)
    assert execute(tmp_path, target) == (case != 'proved', ())
    if case == 'proved':
        path = tmp_path / DATUM
        assert path.is_file()
        if os.name == 'nt':
            return  # no POSIX modes to tighten
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE((path.parent / 'outbox').stat().st_mode) == 0o700
    else:
        assert not (tmp_path / DATUM).exists()


@pytest.mark.parametrize('known', [True, False], ids=['stock-environment', 'unknown-environment'])
def test_shared_reader_needs_a_known_environment_for_the_final_start(tmp_path, known):
    # The 1.0.1+ listener veto reads the launch home's authored environment. The shared reader
    # assumes the stock one unless declared (ruling LAUNCH-ENV), which proves the start; an .env it
    # cannot read leaves the veto undecided, and unknown never admits the startup-only creation.
    mirror(tmp_path)
    consent(tmp_path)
    if not known:
        (tmp_path / '.env').mkdir()
    assert execute(tmp_path, '1.0.2') == (not known, ())
    assert (tmp_path / DATUM).exists() == known


def _owned_elsewhere(monkeypatch, key):
    # Simulate a main file owned by another user without needing privileges to chown it.
    original = View.info

    def info(self, rel='', *, follow_symlinks=True):
        entry = original(self, rel, follow_symlinks=follow_symlinks)
        return replace(entry, owned_by_effective_user=False) if entry is not None and rel == key else entry

    monkeypatch.setattr(View, 'info', info)


@pytest.mark.skipif(os.name == 'nt', reason='requires POSIX modes')
@pytest.mark.parametrize('case', ['reached', 'declaration-only', 'foreign-owner'])
def test_reached_constructor_repairs_owned_mode_before_opening(tmp_path, monkeypatch, case):
    # v1.0.2:hermes_cli/observability/shared_metrics.py:195-218: _ensure_private chmods the directory,
    # outbox and main (best effort) before _ensure_schema opens the file for writing.
    authored_env(monkeypatch)
    path = seed(tmp_path, '1')
    consent(tmp_path)
    if case != 'declaration-only':
        mirror(tmp_path)
    if case == 'foreign-owner':
        _owned_elsewhere(monkeypatch, DATUM)
    path.chmod(0o444)
    before = image(path)
    try:
        skipped, owed = execute(tmp_path, '1.0.2')
        mode = stat.S_IMODE(path.stat().st_mode)
        if case == 'reached':
            assert (skipped, owed) == (False, ())
            assert mode == 0o600
            with closing(sqlite3.connect(path)) as db:
                assert db.execute("SELECT value FROM telemetry_state").fetchall() == [('2',)]
        else:
            # Without the reached repair (or when the chmod cannot succeed) the opener cannot write.
            assert len(owed) == 1 and owed[0].kind == 'damaged'
            denied = f'other-store-open: {DATUM}: stored permissions prevent opening for write.'
            assert owed[0].message == denied
            assert (image(path), mode) == (before, 0o444)
    finally:
        path.chmod(0o644)


def _owned_dir_elsewhere(monkeypatch, key):
    original = View.info

    def info(self, rel='', *, follow_symlinks=True):
        entry = original(self, rel, follow_symlinks=follow_symlinks)
        return replace(entry, owned_by_effective_user=False) if entry is not None and rel == key else entry

    monkeypatch.setattr(View, 'info', info)


class _Cut(Exception):
    pass


@pytest.mark.skipif(os.name == 'nt', reason='requires POSIX modes')
def test_unsearchable_parent_hides_the_modeled_startup(tmp_path, monkeypatch):
    # Tag-faithful control: the modeled startup needs pending_installs, which the tag's is_dir()
    # cannot see below an owned 0400 parent, so the constructor is not reached and nothing is
    # repaired; the declarations cannot open the store either (one member-local line).
    authored_env(monkeypatch)
    path = seed(tmp_path, '1')
    consent(tmp_path)
    mirror(tmp_path)
    before = image(path)
    path.parent.chmod(0o400)
    try:
        _, owed = execute(tmp_path, '1.0.2')
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o400
        assert 'SEARCH_GRANT' not in [r['type'] for r in InstallationJournal(tmp_path).records]
        denied = f'other-store-open: {DATUM}: stored permissions prevent opening.'
        assert [o.message for o in owed] == [denied]
    finally:
        path.parent.chmod(0o755)
    assert image(path) == before


@pytest.mark.skipif(os.name == 'nt', reason='requires POSIX modes')
def test_parent_search_grant_is_restored_when_the_pair_rolls_back(tmp_path, monkeypatch):
    # A pair that fails before COMMIT_INTENT restores the live 0400 parent it granted.
    authored_env(monkeypatch)
    _proved_startup(monkeypatch)
    path = seed(tmp_path, '1')
    consent(tmp_path)
    mirror(tmp_path)
    before = image(path)
    path.parent.chmod(0o400)

    def fail(overlay):
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700  # applied live before the intent
        raise _Cut('verification')

    monkeypatch.setattr(txn, 'verify', fail)
    try:
        with pytest.raises(Exception, match='rolled back'):  # the runner's wrapper
            execute(tmp_path, '1.0.2')
        types = [r['type'] for r in InstallationJournal(tmp_path).records]
        assert 'SEARCH_GRANT' in types and types[-1] == 'TXN_ROLLED_BACK'
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o400
    finally:
        path.parent.chmod(0o755)
    assert image(path) == before


PARENT = DATUM.rpartition('/')[0]


def _proved_startup(monkeypatch):
    # The modeled startup reads pending_installs below the parent: the tag's
    # `directory.is_dir()` (v1.0.2:hermes_cli/observability/shared_metrics_install_run.py:156-160)
    # is False below an unsearchable parent, so this proves the start the way another reach would.
    monkeypatch.setattr(metrics_open, 'reached_boot', lambda ctx, home, machine: True)


@pytest.mark.skipif(os.name == 'nt', reason='requires POSIX modes')
@pytest.mark.parametrize('stored', [0o555, 0o400], ids=['0555', '0400'])
@pytest.mark.parametrize('case', ['reached', 'no-start', 'foreign-owner'])
def test_reached_constructor_repairs_owned_parent_directory(tmp_path, monkeypatch, case, stored):
    # v1.0.2:hermes_cli/observability/shared_metrics.py:195-218: _ensure_private chmods the
    # directory to 0700 before _ensure_schema opens the store, so an owned 0555 or 0400 parent is
    # repaired and the stamp lands (GWB-04). A 0555 grant is published ahead of the renames; an
    # 0400 parent cannot be looked into before, so its repair is applied live under a journaled
    # SEARCH_GRANT before any child is inspected, and rollback restores 0400.
    authored_env(monkeypatch)
    path = seed(tmp_path, '1')
    consent(tmp_path)
    if case != 'no-start':
        mirror(tmp_path)
        if stored == 0o400:
            _proved_startup(monkeypatch)
    if case == 'foreign-owner':
        _owned_dir_elsewhere(monkeypatch, PARENT)
    parent = path.parent
    before = image(path)
    parent.chmod(stored)
    try:
        skipped, owed = execute(tmp_path, '1.0.2')
        repaired = stat.S_IMODE(parent.stat().st_mode)
        types = [r['type'] for r in InstallationJournal(tmp_path).records]
        if case == 'reached':
            assert (skipped, owed) == (False, ())
            assert repaired == 0o700
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
            assert stat.S_IMODE((parent / 'outbox').stat().st_mode) == 0o700
            with closing(sqlite3.connect(path)) as db:
                assert db.execute("SELECT value FROM telemetry_state").fetchall() == [('2',)]
            assert ('SEARCH_GRANT' in types) == (stored == 0o400)
            if stored == 0o400:
                assert types.index('SEARCH_GRANT') < types.index('STAGED') < types.index('COMMIT_INTENT')
            rollback(discover(tmp_path), reporter=Mock(spec=Reporter))
            assert stat.S_IMODE(parent.stat().st_mode) == stored
            parent.chmod(0o755)
            assert image(path) == before and not (parent / 'outbox').exists()
            return
        assert 'SEARCH_GRANT' not in types
        parent.chmod(0o755)
        # No reached repair (declaration-only open) or a chmod a non-owner cannot apply: the stored
        # modes decide; without search access nothing below the parent can be opened at all.
        reason = 'prevent opening.' if stored == 0o400 else 'prevent opening for write.'
        assert [o.message for o in owed] == [f'other-store-open: {DATUM}: stored permissions {reason}']
        assert (repaired, image(path)) == (stored, before)
    finally:
        parent.chmod(0o755)


@pytest.mark.skipif(os.name == 'nt', reason='requires POSIX modes')
@pytest.mark.parametrize('stored', [0o555, 0o400], ids=['0555', '0400'])
@pytest.mark.parametrize('undo', [False, True])
def test_parent_repair_survives_every_commit_cut(tmp_path, monkeypatch, undo, stored):
    # Interrupt the commit after each operation of the gold run, then recover forward or back.
    authored_env(monkeypatch)
    if stored == 0o400:
        _proved_startup(monkeypatch)
    gold = tmp_path / 'gold'
    seed(gold, '1')
    consent(gold)
    mirror(gold)
    (gold / PARENT).chmod(stored)
    try:
        execute(gold, '1.0.2')
        (gold / PARENT).chmod(0o755)
        ops = next(r['data']['operations'] for r in InstallationJournal(gold).records
                   if r['type'] == 'COMMIT_INTENT')
        assert ops[0]['kind'] == 'CHMOD' and ops[0]['rel'] == PARENT
        assert ops[0].get('search_grant' if stored == 0o400 else 'grant') is True
        for n in range(len(ops)):
            root = tmp_path / f'cut-{n}'
            path = seed(root, '1')
            consent(root)
            mirror(root)
            before = image(path)
            (root / PARENT).chmod(stored)

            def cut(index, n=n):
                if index == n:
                    raise _Cut(index)

            with monkeypatch.context() as m:
                m.setattr(txn, 'crash_op', cut)
                with pytest.raises(RecoveryRequiredError):
                    execute(root, '1.0.2')
            recover(discover(root), rollback=undo, reporter=Mock(spec=Reporter))
            parent_mode = stat.S_IMODE((root / PARENT).stat().st_mode)
            (root / PARENT).chmod(0o755)
            with closing(sqlite3.connect(f'file:{path}?mode=ro', uri=True)) as db:
                stamp = db.execute("SELECT value FROM telemetry_state").fetchall()
            if undo:
                assert (parent_mode, stamp, image(path)) == (stored, [('1',)], before), n
            else:
                assert (parent_mode, stamp) == (0o700, [('2',)]), n
    finally:
        for directory, _, _ in tmp_path.walk():
            directory.chmod(0o755)


@pytest.mark.parametrize('pair', [p for t in TARGETS for p in harness.pass_pairs(PASS, t)])
def test_golden(pair, tmp_path):
    root = harness.stage(pair.lineage, pair.from_release, tmp_path)
    assert not execute(root, pair.to_release)[1]
    owned = [harness.Owned(DATUM), harness.Owned(f"profiles/*/{DATUM}")]
    actual = harness.snapshot(root)
    expected = harness.expected(pair.lineage, pair.to_release)
    for key in actual.keys() | expected.keys():
        if key != DATUM and not (key.startswith('profiles/') and key.endswith('/' + DATUM)):
            continue
        differences = harness.changes(key, actual.get(key), expected.get(key), pair.to_release, expand=True)
        # The isolated pass does not reproduce page allocation by earlier/later opens.
        for d in differences:
            assert d.kind == 'catalog' and d.actual['sql'] == d.expected['sql'], d.format()
    harness.assert_rest_untouched(root, pair.lineage, pair.from_release,
                                  owned=[*owned, harness.Owned('.upgrade'), harness.Owned('.upgrade/**')])
    harness.expected.cache_clear()
