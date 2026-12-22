import sqlite3
import stat
from contextlib import closing
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import plan, registry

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


def test_selected_stamp_matches_sqlite_with_user_column_and_trigger(tmp_path):
    path = seed(tmp_path, '1')
    with closing(sqlite3.connect(tmp_path / 'state.db', isolation_level=None)) as db:
        db.execute('CREATE TABLE delivery_obligations(id TEXT)')
    path.parent.joinpath('pending_installs').mkdir()
    (tmp_path / 'config.yaml').write_text('telemetry: {shared_metrics: {enabled: true, send: true}}')
    with (closing(sqlite3.connect(path, isolation_level=None)) as db,
          closing(sqlite3.connect(':memory:')) as want):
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
            assert execute(tmp_path, '1.0.2') == (False, ())
            with closing(sqlite3.connect(path)) as current:
                for table in ('telemetry_state', 'audit'):
                    assert current.execute(f'SELECT * FROM {table}').fetchall() == want.execute(
                        f'SELECT * FROM {table}',
                    ).fetchall()


@pytest.mark.parametrize("case", ['proved', 'bare', 'marker', 'disabled', 'invalid', 'no-send', 'no-pending'])
def test_idle_install_probe_opens_only_under_all_persisted_gates(tmp_path, case):
    if case != 'bare':
        (tmp_path / 'gateway_state.json').write_text('{"desired_state":"running"}')
    if case not in ('bare', 'marker'):
        with closing(sqlite3.connect(tmp_path / 'state.db', isolation_level=None)) as db:
            db.execute('CREATE TABLE delivery_obligations(id TEXT)')
    if case != 'no-pending':
        (tmp_path / DATUM).parent.joinpath('pending_installs').mkdir(parents=True)
    enabled = 'false' if case == 'disabled' else 'true'
    send = 'false' if case == 'no-send' else 'true'
    flags = f"enabled: {enabled}, send: {send}"
    text = 'broken: [' if case == 'invalid' else f'telemetry: {{shared_metrics: {{{flags}}}}}'
    (tmp_path / 'config.yaml').write_text(text)
    assert execute(tmp_path, '1.0.2') == (case != 'proved', ())
    if case == 'proved':
        path = tmp_path / DATUM
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE((path.parent / 'outbox').stat().st_mode) == 0o700
    else:
        assert not (tmp_path / DATUM).exists()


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
