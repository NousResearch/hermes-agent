"""Persisted launch evidence through the engine's read-only home views."""

import codecs
import errno
import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from stat import S_IMODE

import pytest

from hermes_upgrade.engine.home import View, discover, readonly_views
from hermes_upgrade.lib.writers import POSIX
from hermes_upgrade.passes.launch import (
    LaunchFacts,
    gateway_launch_home,
    gateway_start_established,
    scheduler_launch_home,
    scheduler_start_established,
)
from hermes_upgrade.passes.machine import Machine

TARGETS = ['0.20.1', '0.22.1', '1.0.2']
ROUTING = 'CREATE TABLE gateway_routing (scope TEXT, session_key TEXT, entry_json TEXT, updated_at REAL);'
ROW = "INSERT INTO gateway_routing VALUES ('/previous/home/sessions', 'agent:main:local', '{}', 1);"
OBLIGATIONS = 'CREATE TABLE delivery_obligations (id TEXT PRIMARY KEY)'
EXECUTIONS = 'CREATE TABLE executions (id TEXT PRIMARY KEY)'
ROUTE = {
    'session_key': 'agent:main:google_chat:spaces/room', 'session_id': 'session-1',
    'created_at': '2026-08-13T12:00:00+00:00', 'updated_at': '2026-08-13T12:00:00+00:00',
}
S6 = LaunchFacts(supervised=True, supervisor_multiplex=False, foreground_home=False)


def _sql(home, sql, rel='state.db'):
    path = home / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript(sql)


def _file(home, rel, data):
    path = home / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _mirror(home, value, *, bom=False):
    _file(home, 'sessions/sessions.json', (codecs.BOM_UTF8 if bom else b'') + json.dumps(value).encode())


def _status(home, value, *, bom=False):
    _file(home, 'gateway_state.json', (codecs.BOM_UTF8 if bom else b'') + json.dumps(value).encode())


def _snapshot(home):
    def image(path):
        info = path.lstat()
        data = path.read_bytes() if path.is_file() else None
        return data, info.st_ino, S_IMODE(info.st_mode), info.st_mtime_ns

    return {path.relative_to(home): image(path) for path in (home, *home.rglob('*'))}


@pytest.fixture
def check(tmp_path):
    """Do not count read-only SQLite sidecars or collateral files as harmless."""
    def probe(callback):
        before = _snapshot(tmp_path)
        with readonly_views(discover(tmp_path)) as homes:
            callback(homes)
        assert _snapshot(tmp_path) == before

    return probe


def _expect_gateway(check, target, expected, owner):
    def call(homes):
        home = homes[-1]
        selected = None if owner is None else homes[owner]
        assert gateway_start_established(home, target, homes=homes) is expected
        assert gateway_launch_home(home, target, homes=homes) is selected

    check(call)


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize(('sql', 'expected'), [
    (OBLIGATIONS, True), (ROUTING + ROW, True), (ROUTING, None),
    ('CREATE TABLE sessions (id TEXT); INSERT INTO sessions VALUES (\'id\');', None),
    ('CREATE VIEW delivery_obligations AS SELECT 1', None),
])
def test_root_gateway_store(tmp_path, check, target, sql, expected):
    _sql(tmp_path, sql)
    _expect_gateway(check, target, expected, 0 if expected is True else None)


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize(('routes', 'expected'), [
    ({'old-route-map-key': ROUTE}, True), ({'_another_metadata_key': ROUTE}, None),
    ({'id': {**ROUTE, 'updated_at': 'not a datetime'}}, None), ({'id': False}, None),
    ({'id': {**ROUTE, 'session_id': 'a/b'}}, None),
])
def test_root_gateway_mirror(tmp_path, check, target, routes, expected):
    _mirror(tmp_path, routes)
    _expect_gateway(check, target, expected, 0 if expected is True else None)


@pytest.mark.parametrize(('target', 'expected'), [
    ('0.21.5', None), ('0.21.6', True), ('0.22.1', True), ('1.0.2', True),
])
def test_mirror_bom_cutover(tmp_path, check, target, expected):
    _mirror(tmp_path, {'id': ROUTE}, bom=True)
    _expect_gateway(check, target, expected, 0 if expected is True else None)


@pytest.mark.parametrize(('target', 'expected'), [
    ('0.21.5', None), ('0.21.6', False), ('0.22.1', False), ('1.0.2', False),
])
def test_state_bom_cutover(tmp_path, check, target, expected):
    _sql(tmp_path, OBLIGATIONS)
    _status(tmp_path, {'desired_state': 'stopped'}, bom=True)

    def call(homes):
        assert gateway_start_established(homes[0], target, homes=homes, facts=S6) is expected
        assert gateway_launch_home(homes[0], target, homes=homes, facts=S6) is None

    check(call)


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize(('status', 'ledger', 'expected'), [
    (b'{"desired_state":"running"}', False, None),
    (b'{"desired_state":"stopped","gateway_state":"running"}', True, None),
    (b'{"gateway_state":"stopped"}', True, True),
    (b'{', True, None), (b'[]', True, None),
])
def test_intent_is_not_a_positive_proof(tmp_path, check, target, status, ledger, expected):
    _file(tmp_path, 'gateway_state.json', status)
    if ledger:
        _sql(tmp_path, OBLIGATIONS)
    _expect_gateway(check, target, expected, 0 if expected is True else None)


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('data', [b'not sqlite', b'SQLite format 3\0' + bytes(220)])
def test_damaged_store_is_unknown_even_beside_mirror(tmp_path, check, target, data):
    _file(tmp_path, 'state.db', data)
    _mirror(tmp_path, {'id': ROUTE})
    _expect_gateway(check, target, None, None)


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('surface', [OBLIGATIONS, ROUTING + ROW])
def test_named_store_does_not_select_an_independent_launch(tmp_path, check, target, surface):
    _sql(tmp_path / 'profiles/worker', surface)
    _status(tmp_path / 'profiles/worker', {'desired_state': 'running'})
    _expect_gateway(check, target, None, None)
    with readonly_views(discover(tmp_path)) as (root, named):
        assert gateway_start_established(root, target, homes=(root, named)) is None


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('override', ['yaml', 'env', 'legacy'])
def test_proved_root_multiplex_does_not_start_named_home(tmp_path, check, target, override):
    _sql(tmp_path, OBLIGATIONS)
    named = tmp_path / 'profiles/worker'
    _sql(named, ROUTING + ROW)
    if override == 'yaml':
        _file(tmp_path, 'config.yaml', b'gateway: {multiplex_profiles: true}')
    elif override == 'env':
        _file(tmp_path, 'config.yaml', b'gateway: {multiplex_profiles: false}')
        _file(tmp_path, '.env', b'GATEWAY_MULTIPLEX_PROFILES=yes\n')
    else:
        _file(tmp_path, 'gateway.json', b'{"multiplex_profiles":true}')
    _expect_gateway(check, target, False, 0)


@pytest.mark.parametrize('target', ['0.20.1', '0.21.2', '0.21.3', '0.22.2', '1.0.2'])
def test_allowlist_retires_at_0213(tmp_path, check, target):
    _sql(tmp_path, OBLIGATIONS)
    _file(tmp_path / 'profiles/worker', 'SOUL.md', b'identity')
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: true\nmultiplex_profile_allowlist: []\n')
    admitted = target not in ('0.20.1', '0.21.2')
    _expect_gateway(check, target, False if admitted else None, 0 if admitted else None)


@pytest.mark.parametrize(('target', 'uses_allowlist'), [
    ('0.20.1', True), ('0.21.2', True), ('0.21.3', False),
])
@pytest.mark.parametrize(('name', 'value', 'included'), [
    ('worker', 'worker', False), ('worker', '{}', False), ('worker', 'null', True),
    ('worker', '[9, " WORKER ", "a/b"]', True), ('cron', '[cron]', False),
])
def test_early_allowlist_coerces_outer_value_and_validates_names(
    tmp_path, check, target, uses_allowlist, name, value, included,
):
    _sql(tmp_path, OBLIGATIONS)
    _file(tmp_path / 'profiles' / name, 'SOUL.md', b'identity')
    _file(tmp_path, 'config.yaml', f'multiplex_profiles: true\nmultiplex_profile_allowlist: {value}'.encode())
    served = not uses_allowlist or included
    _expect_gateway(check, target, False if served else None, 0 if served else None)


@pytest.mark.parametrize('target', ['0.21.5', '0.22.1', '1.0.2'])
@pytest.mark.parametrize('standalone', [False, True])
def test_parked_or_standalone_profile_is_not_served_by_root(tmp_path, check, target, standalone):
    _sql(tmp_path, OBLIGATIONS)
    _file(tmp_path, 'config.yaml', b'gateway: {multiplex_profiles: true}')
    named = tmp_path / 'profiles/worker'
    _file(named, 'SOUL.md', b'identity')
    if standalone:
        _file(named, 'config.yaml', b'gateway: {standalone: true}')
    else:
        _file(named, 'gateway.parked', b'')
    _expect_gateway(check, target, None, None)


@pytest.mark.parametrize(('target', 'expected'), [
    ('0.20.1', False), ('0.21.4', True), ('0.22.1', True), ('1.0.2', True),
])
def test_supervisor_fold_of_running_child_overrides_root_stop(tmp_path, check, target, expected):
    _sql(tmp_path, OBLIGATIONS)
    _status(tmp_path, {'desired_state': 'stopped'})
    named = tmp_path / 'profiles/worker'
    _file(named, 'SOUL.md', b'identity')
    _status(named, {'gateway_state': 'degraded'})

    def call(homes):
        root = homes[0]
        assert gateway_start_established(root, target, homes=homes, facts=S6) is expected

    check(call)


@pytest.mark.parametrize(('target', 'expected'), [
    ('0.21.5', False), ('0.21.6', True), ('0.22.1', True), ('1.0.2', True),
])
def test_named_supervised_standalone_needs_eligible_slot_and_surface(tmp_path, check, target, expected):
    named = tmp_path / 'profiles/worker'
    _file(named, 'SOUL.md', b'identity')
    _file(named, 'config.yaml', b'gateway: {standalone: true}')
    _status(named, {'desired_state': 'running'})
    _sql(named, OBLIGATIONS)

    def call(homes):
        owner = homes[-1]
        assert gateway_start_established(owner, target, homes=homes, facts=S6) is expected
        assert gateway_launch_home(owner, target, homes=homes, facts=S6) is (owner if expected else None)

    check(call)


@pytest.mark.parametrize('target', [
    '0.20.1', '0.21.0', '0.21.1', '0.21.2', '0.21.3', '0.21.4', '0.21.6', '1.0.2',
])
@pytest.mark.parametrize('parent_mux', [True, False, None])
def test_early_s6_parent_override_wins_over_stored_mux(tmp_path, check, target, parent_mux):
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: false')
    named = tmp_path / 'profiles/worker'
    _file(named, 'SOUL.md', b'identity')
    _file(named, 'config.yaml', b'gateway: {standalone: true}')
    _status(named, {'desired_state': 'running'})
    _sql(named, OBLIGATIONS)
    facts = replace(S6, supervisor_multiplex=parent_mux)

    def call(homes):
        expected = not parent_mux if parent_mux is not None else None
        if target == '0.21.4':
            expected = False
        elif target in ('0.21.6', '1.0.2'):
            expected = True
        assert gateway_start_established(homes[-1], target, homes=homes, facts=facts) is expected

    check(call)


@pytest.mark.parametrize('target', ['0.22.1', '0.23.4', '1.0.2'])
@pytest.mark.parametrize('explicit', [False, True])
def test_named_guard_distinguishes_raw_explicit_flag_from_legacy(tmp_path, check, target, explicit):
    named = tmp_path / 'profiles/worker'
    _sql(named, OBLIGATIONS)
    _file(named, 'config.yaml' if explicit else 'gateway.json',
          b'multiplex_profiles: true' if explicit else b'{"multiplex_profiles":true}')
    facts = LaunchFacts(independent_homes=frozenset({'profile:worker'}))

    def call(homes):
        home = homes[-1]
        assert gateway_start_established(home, target, homes=homes, facts=facts) is not explicit
        assert gateway_launch_home(home, target, homes=homes, facts=facts) is (None if explicit else home)

    check(call)


@pytest.mark.parametrize(('target', 'expected'), [
    ('0.23.3', True), ('0.23.4', False), ('0.23.6', False), ('1.0.2', False),
])
def test_run_elsewhere_marker_vetoes_gateway_at_0234(tmp_path, check, target, expected):
    _sql(tmp_path, OBLIGATIONS)
    _file(tmp_path, 'profiles_run_elsewhere/default.json', b'')
    _expect_gateway(check, target, expected, 0 if expected else None)


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize(('sql', 'marker', 'expected'), [
    (EXECUTIONS, None, None),
    (EXECUTIONS, ('ticker_heartbeat', b'1700000000.25'), True),
    (EXECUTIONS, ('ticker_last_success', b'1700000000.25'), True),
    (EXECUTIONS, ('ticker_last_error', b'1700000000.25\nOSError: failed\n'), True),
    (EXECUTIONS, ('ticker_heartbeat', b'nan'), None),
    (EXECUTIONS + "; INSERT INTO executions VALUES ('builtin')", None, None),
    ('CREATE TABLE unrelated (id TEXT)', ('ticker_heartbeat', b'1700000000.25'), None),
])
def test_scheduler_needs_execution_ledger(tmp_path, check, target, sql, marker, expected):
    _sql(tmp_path, sql, 'cron/executions.db')
    _file(tmp_path, 'cron/jobs.json', b'{"jobs":[]}')
    if marker:
        _file(tmp_path, f'cron/{marker[0]}', marker[1])

    def call(homes):
        home = homes[0]
        assert scheduler_start_established(home, target, homes=homes) is expected
        assert scheduler_launch_home(home, target, homes=homes) is None  # ledger cannot identify the process
        off = LaunchFacts(gateway_ticker=False, desktop_home=False)
        assert scheduler_start_established(home, target, homes=homes, facts=off) is (
            None if expected is None else False
        )

    check(call)


@pytest.mark.parametrize('target', ['0.20.5', '0.20.6', '0.22.1', '1.0.2'])
@pytest.mark.parametrize('ticker', [False, True])
def test_incident_only_ledger_has_release_boundary(tmp_path, check, target, ticker):
    _sql(tmp_path, 'CREATE TABLE cron_incidents (id TEXT PRIMARY KEY)', 'cron/executions.db')
    if ticker:
        _file(tmp_path, 'cron/ticker_heartbeat', b'1700000000')
    expected = True if ticker and target != '0.20.5' else None

    def call(homes):
        assert scheduler_start_established(homes[0], target, homes=homes) is expected

    check(call)


@pytest.mark.parametrize(('marker', 'before', 'after'), [
    ('tombstone', '0.20.6', '0.21.0'), ('ghost', '0.21.3', '0.21.4'),
])
def test_scheduler_excludes_non_live_named_home(tmp_path, check, marker, before, after):
    named = tmp_path / 'profiles/worker'
    _sql(named, EXECUTIONS, 'cron/executions.db')
    _file(named, 'cron/ticker_heartbeat', b'1700000000')
    if marker == 'tombstone':
        _file(named, 'SOUL.md', b'identity')
        _file(tmp_path, 'profiles/.deleted/worker', b'')

    def call(homes):
        home = homes[-1]
        assert scheduler_start_established(home, before, homes=homes) is True
        for target in (after, '1.0.2'):
            assert scheduler_start_established(home, target, homes=homes) is False
            assert scheduler_launch_home(home, target, homes=homes) is None

    check(call)


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('file', [None, b'not a database'])
def test_jobs_and_gateway_are_not_scheduler_proof(tmp_path, check, target, file):
    _file(tmp_path, 'cron/jobs.json', b'{"jobs":[{"id":"a"}]}')
    _sql(tmp_path, OBLIGATIONS)
    if file is not None:
        _file(tmp_path, 'cron/executions.db', file)

    def call(homes):
        home = homes[0]
        assert gateway_start_established(home, target, homes=homes) is True
        assert scheduler_start_established(home, target, homes=homes) is None
        assert scheduler_launch_home(home, target, homes=homes) is None

    check(call)


@pytest.mark.parametrize('target', ['0.20.1', '0.20.2', '0.22.1', '1.0.2'])
@pytest.mark.parametrize('embedded', [False, True])
def test_scheduler_process_home_is_not_the_profile_data_home(tmp_path, check, target, embedded):
    named = tmp_path / 'profiles/worker'
    _file(named, 'SOUL.md', b'identity')
    _sql(named, EXECUTIONS, 'cron/executions.db')
    _file(named, 'cron/ticker_heartbeat', b'1700000000')
    facts = LaunchFacts(gateway_ticker=embedded, desktop_home=False if embedded else 'root')
    if embedded:
        _sql(tmp_path, OBLIGATIONS)
        _file(tmp_path, 'config.yaml', b'multiplex_profiles: true')

    def call(homes):
        root, home = homes
        supported = target != '0.20.1' if embedded else target in ('0.22.1', '1.0.2')
        assert scheduler_start_established(home, target, homes=homes, facts=facts) is supported
        assert scheduler_start_established(root, target, homes=homes, facts=facts) is None
        assert scheduler_launch_home(home, target, homes=homes, facts=facts) is (root if supported else None)
        if embedded and supported:
            ambiguous = replace(facts, desktop_home='profile:worker')
            same = replace(facts, desktop_home='root')
            assert scheduler_launch_home(home, target, homes=homes, facts=ambiguous) is None
            assert scheduler_launch_home(home, target, homes=homes, facts=same) is root

    check(call)


@pytest.mark.parametrize(('target', 'expected'), [('0.23.1', True), ('0.23.2', False), ('1.0.2', False)])
def test_foreground_named_home_is_not_supervised_root_slot(tmp_path, check, target, expected):
    _sql(tmp_path, OBLIGATIONS)
    _status(tmp_path, {'desired_state': 'running'})
    named = tmp_path / 'profiles/worker'
    _sql(named, ROUTING + ROW)
    facts = replace(S6, foreground_home='profile:worker')

    def call(homes):
        root, home = homes
        assert gateway_start_established(root, target, homes=homes, facts=facts) is expected
        assert gateway_launch_home(home, target, homes=homes, facts=facts) is (None if expected else home)

    check(call)


@pytest.mark.parametrize('target', ['1.0.0', '1.0.1', '1.0.2'])
@pytest.mark.parametrize(('port', 'final'), [(b'false', False), (b'"00080"', True), (b'${MISSING}', None)])
def test_private_listener_bad_port_is_a_startup_veto(tmp_path, check, target, port, final):
    _sql(tmp_path, OBLIGATIONS)
    _file(tmp_path, 'config.yaml', b'gateway: {api_port: ' + port + b'}' if b'$' not in port
          else b'gateway:\n  api_port: ' + port)
    expected = True if target == '1.0.0' else final
    _expect_gateway(check, target, expected, 0 if expected is True else None)


@pytest.mark.parametrize(('target', 'expected'), [('0.20.1', None), ('0.21.4', 0), ('1.0.2', 0)])
def test_retired_mux_false_needs_proved_clear_implicit_blockers(tmp_path, check, target, expected):
    _sql(tmp_path, OBLIGATIONS)
    _file(tmp_path, 'config.yaml', b'gateway: {multiplex_profiles: false}')
    _file(tmp_path / 'profiles/worker', 'SOUL.md', b'identity')

    def call(homes):
        root, home = homes
        assert gateway_launch_home(home, target, homes=homes) is None
        cleared = LaunchFacts(implicit_blocked=False)
        owner = gateway_launch_home(home, target, homes=homes, facts=cleared)
        assert owner is (None if expected is None else root)

    check(call)


@pytest.mark.parametrize(('target', 'served'), [('0.20.6', True), ('0.21.0', False), ('1.0.2', False)])
def test_gateway_roster_excludes_tombstone_at_0210(tmp_path, check, target, served):
    _sql(tmp_path, OBLIGATIONS)
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: true')
    _file(tmp_path, 'profiles/worker/SOUL.md', b'identity')
    _file(tmp_path, 'profiles/.deleted/worker', b'')
    _expect_gateway(check, target, False if served else None, 0 if served else None)


@pytest.mark.parametrize('target', TARGETS)
def test_wal_probe_preserves_all_files_and_reads_committed_rows(tmp_path, check, target):
    with closing(sqlite3.connect(tmp_path / 'state.db', autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=wal').fetchone()
        db.executescript(ROUTING + ROW)
        assert (tmp_path / 'state.db-wal').stat().st_size
        _expect_gateway(check, target, True, 0)


@pytest.mark.parametrize('target', TARGETS)
def test_installation_input_access_denied_is_unknown_not_eio(tmp_path, target):
    _sql(tmp_path, OBLIGATIONS)
    _status(tmp_path, {'desired_state': 'running'})
    (tmp_path / 'gateway_state.json').chmod(0)
    with readonly_views(discover(tmp_path)) as homes:
        home = homes[0]
        info = home.info('gateway_state.json')
        assert info is not None
        if info.mode is None:
            pytest.skip('requires POSIX modes')
        assert gateway_start_established(home, target, homes=homes) is None
        assert gateway_launch_home(home, target, homes=homes) is None


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('suffix', ['-wal', '-shm', '-journal'])
def test_unreadable_sqlite_companion_is_unknown_before_probe(tmp_path, target, suffix):
    _sql(tmp_path, OBLIGATIONS)
    rel = 'state.db' + suffix
    _file(tmp_path, rel, b'not readable')
    (tmp_path / rel).chmod(0)
    with readonly_views(discover(tmp_path)) as homes:
        info = homes[0].info(rel)
        assert info is not None
        if info.mode is None:
            pytest.skip('requires POSIX modes')
        assert gateway_start_established(homes[0], target, homes=homes) is None
        assert gateway_launch_home(homes[0], target, homes=homes) is None


def test_view_permission_error_is_fatal_with_readable_input(tmp_path, monkeypatch):
    _sql(tmp_path, OBLIGATIONS)
    failure = PermissionError(errno.EACCES, 'probe directory denied')

    def denied(self, name):
        raise failure

    monkeypatch.setattr(View, 'store_reader', denied)
    with readonly_views(discover(tmp_path)) as homes, pytest.raises(PermissionError) as caught:
        gateway_start_established(homes[0], '1.0.2', homes=homes)
    assert caught.value is failure


@pytest.mark.xfail(
    strict=True, raises=RecursionError, reason='effective_config.build_environment walks cycles',
)
def test_recursive_config_shared_environment_reader(tmp_path, check):
    _sql(tmp_path, OBLIGATIONS)
    _file(tmp_path, 'config.yaml', b'a: &x [*x]')
    machine = Machine('linux', POSIX, lambda: datetime.now(UTC), UTC, lambda: '0' * 32,
                      1000, 'test', lambda _: 'ext4', (3, 53), True, True)

    def call(homes):
        assert gateway_start_established(homes[0], '1.0.2', homes=homes, machine=machine) is None

    check(call)


@pytest.mark.parametrize('target', ['0.21.4', '1.0.2'])
def test_resolver_rejects_missing_installation_members(tmp_path, check, target):
    _sql(tmp_path, OBLIGATIONS)
    _status(tmp_path, {'desired_state': 'stopped'})
    _file(tmp_path, 'profiles/worker/SOUL.md', b'identity')
    _status(tmp_path / 'profiles/worker', {'desired_state': 'running'})

    def call(homes):
        root, named = homes
        questions = (
            gateway_start_established, gateway_launch_home,
            scheduler_start_established, scheduler_launch_home,
        )
        for fn in questions:
            for home, subset in ((root, ()), (root, (root,)), (named, (root,)), (named, (named,))):
                with pytest.raises(ValueError, match='complete installation'):
                    fn(home, target, homes=subset, facts=S6)
        assert gateway_start_established(root, target, homes=homes, facts=S6) is True

    check(call)


@pytest.mark.parametrize('target', TARGETS)
def test_only_s6_selector_can_veto_from_desired_stop(tmp_path, check, target):
    _sql(tmp_path, OBLIGATIONS)
    _status(tmp_path, {'desired_state': 'stopped'})

    def call(homes):
        for facts, expected in ((LaunchFacts(), None), (LaunchFacts(supervised=False), None), (S6, False)):
            assert gateway_start_established(homes[0], target, homes=homes, facts=facts) is expected

    check(call)


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('method', ['read_bytes', 'store_reader', 'read_prefix'])
def test_view_io_failure_propagates(tmp_path, target, method, monkeypatch):
    _sql(tmp_path, OBLIGATIONS)
    _sql(tmp_path, EXECUTIONS, 'cron/executions.db')
    _status(tmp_path, {'desired_state': 'running'})

    def broken(self, *args):
        raise OSError(errno.EIO, 'injected engine I/O failure')

    monkeypatch.setattr(View, method, broken)
    with readonly_views(discover(tmp_path)) as homes:
        home = homes[0]
        with pytest.raises(OSError, match='injected engine I/O failure'):
            gateway_start_established(home, target, homes=homes)
        if method != 'read_bytes':
            with pytest.raises(OSError, match='injected engine I/O failure'):
                scheduler_start_established(home, target, homes=homes)
