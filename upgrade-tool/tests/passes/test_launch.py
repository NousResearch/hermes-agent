"""Persisted launch evidence through the engine's read-only home views."""

import codecs
import errno
import json
import os
import random
import re
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from stat import S_IMODE

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.home import View, discover, readonly_views
from hermes_upgrade.lib import effective_config
from hermes_upgrade.lib.writers import POSIX, WINDOWS
from hermes_upgrade.passes import launch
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
# Tagged declarations as the writers create them (floor shapes; later shapes in the LM2 tests below).
OBLIGATIONS = """CREATE TABLE delivery_obligations (obligation_id TEXT PRIMARY KEY, session_key TEXT NOT NULL,
    platform TEXT NOT NULL, chat_id TEXT NOT NULL, thread_id TEXT, content TEXT NOT NULL, state TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL, updated_at REAL NOT NULL,
    owner_pid INTEGER, owner_started_at INTEGER, last_error TEXT)"""
EXECUTIONS = """CREATE TABLE executions (id TEXT PRIMARY KEY, job_id TEXT NOT NULL, source TEXT NOT NULL,
    process_id TEXT NOT NULL, pid INTEGER NOT NULL, process_started_at INTEGER,
    status TEXT NOT NULL CHECK(status IN ('claimed','running','completed','failed','unknown')),
    claimed_at TEXT NOT NULL, started_at TEXT, finished_at TEXT, error TEXT);
CREATE INDEX idx_executions_job_claimed ON executions(job_id, claimed_at DESC, id DESC);
CREATE INDEX idx_executions_status_claimed ON executions(status, claimed_at DESC, id DESC)"""
INCIDENTS = """CREATE TABLE cron_incidents (id TEXT PRIMARY KEY, job_id TEXT NOT NULL,
    error_sig TEXT NOT NULL, state TEXT NOT NULL, failure_type TEXT NOT NULL DEFAULT 'unknown',
    first_seen_at TEXT NOT NULL, last_seen_at TEXT NOT NULL, acked_at TEXT, closed_at TEXT,
    error TEXT NOT NULL, output_file TEXT)"""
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
def check(tmp_path, monkeypatch):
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
    (OBLIGATIONS, True), (ROUTING + ROW, None), (ROUTING, None),
    ('CREATE TABLE sessions (id TEXT); INSERT INTO sessions VALUES (\'id\');', None),
    ('CREATE VIEW delivery_obligations AS SELECT 1', None),
])
def test_root_gateway_store(tmp_path, check, target, sql, expected):
    _sql(tmp_path, sql)
    if sql == OBLIGATIONS and target != '0.20.1':
        expected = None
    _expect_gateway(check, target, expected, 0 if expected is True else None)


@pytest.mark.parametrize(('target', 'expected'), [('0.21.0', True), ('0.21.1', None), ('0.21.4', None)])
def test_salvage_obligations_table_is_not_gateway_proof(tmp_path, check, target, expected):
    _sql(tmp_path, OBLIGATIONS)
    _expect_gateway(check, target, expected, 0 if expected else None)
    _mirror(tmp_path, {'route': ROUTE})
    _expect_gateway(check, target, True, 0)


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize(('routes', 'expected'), [
    ({'old-route-map-key': ROUTE}, True), ({'_another_metadata_key': ROUTE}, None),
    ({'id': {**ROUTE, 'updated_at': 'not a datetime'}}, None), ({'id': False}, None),
    ({'id': {**ROUTE, 'session_id': 'a/b'}}, None),
    ({'id': {**ROUTE, 'session_key': '../a'}}, None),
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
    _mirror(tmp_path, {'route': ROUTE})
    _status(tmp_path, {'desired_state': 'stopped'}, bom=True)

    def call(homes):
        assert gateway_start_established(homes[0], target, homes=homes, facts=S6) is expected
        assert gateway_launch_home(homes[0], target, homes=homes, facts=S6) is None

    check(call)


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize(('status', 'ledger', 'expected'), [
    (b'{"desired_state":"running"}', False, None),
    (b'{"desired_state":"running"}', True, True),
    (b'{"desired_state":"stopped","gateway_state":"running"}', True, None),
    (b'{"gateway_state":"stopped"}', True, True),
    (b'{', True, None), (b'[]', True, None),
])
def test_intent_is_not_a_positive_proof(tmp_path, check, target, status, ledger, expected):
    _file(tmp_path, 'gateway_state.json', status)
    if ledger:
        _mirror(tmp_path, {'route': ROUTE})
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
    _mirror(tmp_path, {'route': ROUTE})
    named = tmp_path / 'profiles/worker'
    _sql(named, ROUTING + ROW)
    if override == 'yaml':
        _file(tmp_path, 'config.yaml', b'gateway: {multiplex_profiles: true}')
    elif override == 'env':
        _file(tmp_path, 'config.yaml', b'gateway: {multiplex_profiles: false}')
        _file(tmp_path, '.env', b'GATEWAY_MULTIPLEX_PROFILES=yes\n')
    else:
        _file(tmp_path, 'gateway.json', b'{"multiplex_profiles":true}')
    _expect_gateway(check, target, None, 0)


@pytest.mark.parametrize('target', ['0.20.1', '0.21.2', '0.21.3', '0.22.2', '1.0.2'])
def test_allowlist_retires_at_0213(tmp_path, check, target):
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path / 'profiles/worker', 'SOUL.md', b'identity')
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: true\nmultiplex_profile_allowlist: []\n')
    admitted = target not in ('0.20.1', '0.21.2')
    _expect_gateway(check, target, None, 0 if admitted else None)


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
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path / 'profiles' / name, 'SOUL.md', b'identity')
    _file(tmp_path, 'config.yaml', f'multiplex_profiles: true\nmultiplex_profile_allowlist: {value}'.encode())
    served = not uses_allowlist or included
    _expect_gateway(check, target, None, 0 if served else None)


@pytest.mark.parametrize('target', ['0.21.5', '0.22.1', '1.0.2'])
@pytest.mark.parametrize('standalone', [False, True])
def test_parked_or_standalone_profile_is_not_served_by_root(tmp_path, check, target, standalone):
    _mirror(tmp_path, {'route': ROUTE})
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
    _mirror(tmp_path, {'route': ROUTE})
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
    _mirror(named, {'route': ROUTE})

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
    _mirror(named, {'route': ROUTE})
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
    _mirror(named, {'route': ROUTE})
    _file(named, 'SOUL.md', b'identity')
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
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'profiles_run_elsewhere/default.json', b'')
    _expect_gateway(check, target, expected, 0 if expected else None)


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize(('sql', 'marker', 'expected'), [
    (EXECUTIONS, None, None),
    (EXECUTIONS, ('ticker_heartbeat', b'1700000000.25'), True),
    (EXECUTIONS, ('ticker_last_success', b'1700000000.25'), True),
    (EXECUTIONS, ('ticker_last_error', b'1700000000.25\nOSError: failed\n'), True),
    (EXECUTIONS, ('ticker_heartbeat', b'nan'), None),
    (EXECUTIONS + "; INSERT INTO executions (id, job_id, source, process_id, pid, status, claimed_at)"
     " VALUES ('builtin', 'job', 'manual', 'p', 1, 'completed', '2026-08-13T12:00:00+00:00')", None, None),
    (b'garbage', ('ticker_heartbeat', b'1700000000.25'), None),
    ('CREATE TABLE unrelated (id TEXT)', ('ticker_heartbeat', b'1700000000.25'), None),
])
def test_scheduler_needs_execution_ledger(tmp_path, check, target, sql, marker, expected):
    if isinstance(sql, bytes):
        _file(tmp_path, 'cron/executions.db', sql)
    else:
        _sql(tmp_path, sql, 'cron/executions.db')
    _file(tmp_path, 'cron/jobs.json', b'{"jobs":[]}')
    if marker:
        _file(tmp_path, f'cron/{marker[0]}', marker[1])

    def call(homes):
        home = homes[0]
        assert scheduler_start_established(home, target, homes=homes) is expected
        assert scheduler_launch_home(home, target, homes=homes) is None  # ledger cannot identify the process
        desktop = LaunchFacts(gateway_ticker=False, desktop_home='root')
        assert scheduler_start_established(home, target, homes=homes, facts=desktop) is expected
        off = LaunchFacts(gateway_ticker=False, desktop_home=False)
        assert scheduler_start_established(home, target, homes=homes, facts=off) is (
            None if expected is None else False
        )

    check(call)


@pytest.mark.parametrize('target', ['0.20.5', '0.20.6', '0.22.1', '1.0.2'])
@pytest.mark.parametrize('ticker', [False, True])
def test_incident_only_ledger_has_release_boundary(tmp_path, check, target, ticker):
    _sql(tmp_path, INCIDENTS, 'cron/executions.db')
    if ticker:
        _file(tmp_path, 'cron/ticker_heartbeat', b'1700000000.0')
    expected = True if ticker and target != '0.20.5' else None

    def call(homes):
        facts = LaunchFacts(gateway_ticker=False, desktop_home='root')
        assert scheduler_start_established(homes[0], target, homes=homes, facts=facts) is expected

    check(call)


@pytest.mark.parametrize(('marker', 'before', 'after'), [
    ('tombstone', '0.20.6', '0.21.0'), ('ghost', '0.21.3', '0.21.4'),
])
def test_scheduler_excludes_non_live_named_home(tmp_path, check, marker, before, after):
    named = tmp_path / 'profiles/worker'
    _sql(named, EXECUTIONS, 'cron/executions.db')
    _file(named, 'cron/ticker_heartbeat', b'1700000000.0')
    if marker == 'tombstone':
        _file(named, 'SOUL.md', b'identity')
        _file(tmp_path, 'profiles/.deleted/worker', b'')

    def call(homes):
        home = homes[-1]
        facts = LaunchFacts(gateway_ticker=False, desktop_home='profile:worker')
        assert scheduler_start_established(home, before, homes=homes, facts=facts) is True
        for target in (after, '1.0.2'):
            assert scheduler_start_established(home, target, homes=homes) is False
            assert scheduler_launch_home(home, target, homes=homes) is None

    check(call)


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('file', [None, b'not a database'])
def test_jobs_and_gateway_are_not_scheduler_proof(tmp_path, check, target, file):
    _file(tmp_path, 'cron/jobs.json', b'{"jobs":[{"id":"a"}]}')
    _mirror(tmp_path, {'route': ROUTE})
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
    _file(named, 'cron/ticker_heartbeat', b'1700000000.0')
    facts = LaunchFacts(gateway_ticker=embedded, desktop_home=False if embedded else 'root')
    if embedded:
        _mirror(tmp_path, {'route': ROUTE})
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
    _mirror(tmp_path, {'route': ROUTE})
    _status(tmp_path, {'desired_state': 'running'})
    named = _named(tmp_path)
    _mirror(named, {'route': ROUTE})
    facts = replace(S6, foreground_home='profile:worker')

    def call(homes):
        root, home = homes
        assert gateway_start_established(root, target, homes=homes, facts=facts) is expected
        assert gateway_launch_home(home, target, homes=homes, facts=facts) is (None if expected else home)

    check(call)


@pytest.mark.parametrize('target', ['1.0.0', '1.0.1', '1.0.2'])
@pytest.mark.parametrize(('port', 'final'), [(b'false', False), (b'"00080"', True), (b'${MISSING}', None)])
def test_private_listener_bad_port_is_a_startup_veto(tmp_path, check, target, port, final):
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', b'gateway: {api_port: ' + port + b'}' if b'$' not in port
          else b'gateway:\n  api_port: ' + port)
    expected = True if target == '1.0.0' else final
    _expect_gateway(check, target, expected, 0 if expected is True else None)


@pytest.mark.parametrize(('target', 'expected'), [('0.20.1', None), ('0.21.4', 0), ('1.0.2', 0)])
def test_retired_mux_false_needs_proved_clear_implicit_blockers(tmp_path, check, target, expected):
    _mirror(tmp_path, {'route': ROUTE})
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
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: true')
    _file(tmp_path, 'profiles/worker/SOUL.md', b'identity')
    _file(tmp_path, 'profiles/.deleted/worker', b'')
    _expect_gateway(check, target, None if served else False, 0 if served else None)


@pytest.mark.parametrize('target', TARGETS)
def test_wal_probe_preserves_all_files_and_reads_committed_rows(tmp_path, check, target):
    with closing(sqlite3.connect(tmp_path / 'state.db', autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=wal').fetchone()
        db.executescript(ROUTING + ROW)
        assert (tmp_path / 'state.db-wal').stat().st_size
        _expect_gateway(check, target, None, None)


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
        gateway_start_established(homes[0], '0.20.1', homes=homes)
    assert caught.value is failure


@pytest.mark.xfail(
    strict=True, raises=RecursionError, reason='effective_config.build_environment walks cycles',
)
def test_recursive_config_shared_environment_reader(tmp_path):
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', b'a: &x [*x]')
    machine = Machine('linux', POSIX, lambda: datetime.now(UTC), UTC, lambda: '0' * 32,
                      1000, 'test', lambda _: 'ext4', (3, 53), True, True)

    with readonly_views(discover(tmp_path)) as homes:
        effective_config.build_environment('1.0.2', homes[0], machine)


@pytest.mark.parametrize('target', ['0.21.4', '1.0.2'])
def test_resolver_rejects_missing_installation_members(tmp_path, check, target):
    _mirror(tmp_path, {'route': ROUTE})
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
    _mirror(tmp_path, {'route': ROUTE})
    _status(tmp_path, {'desired_state': 'stopped'})

    def call(homes):
        for facts, expected in ((LaunchFacts(), None), (LaunchFacts(supervised=False), None), (S6, False)):
            assert gateway_start_established(homes[0], target, homes=homes, facts=facts) is expected

    check(call)


@pytest.mark.parametrize('target', ['0.20.1', '0.22.2', '0.22.1', '1.0.2'])
@pytest.mark.parametrize('selection', [frozenset(), frozenset({'root'}), frozenset({'profile:worker'})])
def test_independent_selection_and_named_guard_edge(tmp_path, check, target, selection):
    named = tmp_path / 'profiles/worker'
    _mirror(named, {'route': ROUTE})
    _file(named, 'config.yaml', b'multiplex_profiles: true')
    expected = None
    if 'profile:worker' in selection:
        expected = target in ('0.20.1', '0.22.2')

    def call(homes):
        facts = LaunchFacts(independent_homes=selection)
        assert gateway_start_established(homes[-1], target, homes=homes, facts=facts) is expected

    check(call)


@pytest.mark.parametrize('target', ['0.20.1', '0.21.3', '0.21.4', '1.0.2'])
@pytest.mark.parametrize('supervised', [None, False, True])
def test_supervised_selection_at_fold_edge(tmp_path, check, target, supervised):
    _mirror(tmp_path, {'route': ROUTE})
    _status(tmp_path, {'desired_state': 'stopped'})
    _file(tmp_path, 'profiles/worker/SOUL.md', b'identity')
    _status(tmp_path / 'profiles/worker', {'desired_state': 'running'})
    facts = replace(S6, supervised=supervised)
    expected = None if supervised is not True else target in ('0.21.4', '1.0.2')
    check(lambda homes: _check_fact_answers(homes, target, facts, expected))


def _check_fact_answers(homes, target, facts, gateway):
    assert gateway_start_established(homes[0], target, homes=homes, facts=facts) is gateway


@pytest.mark.parametrize('target', ['0.23.1', '0.23.2', '1.0.2'])
@pytest.mark.parametrize('foreground', [None, False, 'root', 'profile:worker'])
def test_foreground_owner_values_at_cutover(tmp_path, check, target, foreground):
    _mirror(tmp_path, {'route': ROUTE})
    _status(tmp_path, {'desired_state': 'running'})
    _file(tmp_path, 'profiles/worker/SOUL.md', b'identity')
    facts = replace(S6, foreground_home=foreground)
    expected = True if target == '0.23.1' or foreground in (False, 'root') else (
        None if foreground is None else False
    )
    check(lambda homes: _check_fact_answers(homes, target, facts, expected))


@pytest.mark.parametrize('target', ['0.21.3', '0.21.4', '1.0.2'])
@pytest.mark.parametrize('blocked', [None, False, True])
def test_implicit_preflight_values_at_cutover(tmp_path, check, target, blocked):
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'profiles/worker/SOUL.md', b'identity')

    def call(homes):
        selected = homes[0] if blocked is False and target != '0.21.3' else None
        facts = LaunchFacts(implicit_blocked=blocked)
        assert gateway_launch_home(homes[-1], target, homes=homes, facts=facts) is selected

    check(call)


@pytest.mark.parametrize('target', ['0.20.1', '0.20.2', '0.23.6', '1.0.0', '1.0.2'])
@pytest.mark.parametrize('ticker', [None, False, True])
def test_gateway_ticker_fact_values_at_ledger_and_sessions_edges(tmp_path, check, target, ticker):
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: true')
    named = tmp_path / 'profiles/worker'
    _file(named, 'SOUL.md', b'identity')
    _sql(named, EXECUTIONS, 'cron/executions.db')
    _file(named, 'cron/ticker_heartbeat', b'1700000000.0')

    def call(homes):
        facts = LaunchFacts(gateway_ticker=ticker, desktop_home=False)
        selected = homes[0] if ticker is True and target != '0.20.1' else None
        assert scheduler_launch_home(homes[-1], target, homes=homes, facts=facts) is selected

    check(call)


@pytest.mark.parametrize('target', ['0.20.5', '0.20.6', '0.21.2', '0.21.3', '0.21.4', '0.21.5', '1.0.2'])
@pytest.mark.parametrize('desktop', [None, False, 'root', 'profile:worker'])
def test_desktop_owner_values_at_fleet_and_ownership_edges(tmp_path, check, target, desktop):
    named = tmp_path / 'profiles/worker'
    _file(named, 'SOUL.md', b'identity')
    _sql(named, EXECUTIONS, 'cron/executions.db')
    _file(named, 'cron/ticker_heartbeat', b'1700000000.0')

    def call(homes):
        facts = LaunchFacts(gateway_ticker=False, desktop_home=desktop)
        expected = None
        if desktop == 'profile:worker':
            expected = homes[-1]
        if desktop == 'root' and target != '0.20.5':
            expected = homes[0]
        assert scheduler_launch_home(homes[-1], target, homes=homes, facts=facts) is expected

    check(call)


@pytest.mark.parametrize(('kind', 'before', 'after'), [
    ('tombstone', '0.20.6', '0.21.0'), ('ghost', '0.21.3', '0.21.4'),
])
@pytest.mark.parametrize('foreground', [False, True])
def test_stored_profile_veto_beats_gateway_launch_facts(tmp_path, check, kind, before, after, foreground):
    named = tmp_path / 'profiles/worker'
    _mirror(named, {'route': ROUTE})
    if kind == 'tombstone':
        _file(tmp_path, 'profiles/.deleted/worker', b'')
        _file(named, 'SOUL.md', b'identity')
    facts = (LaunchFacts(foreground_home='profile:worker') if foreground else
             LaunchFacts(independent_homes=frozenset({'profile:worker'})))

    def call(homes):
        home = next(h for h in homes if h.profile == 'worker')
        assert gateway_start_established(home, before, homes=homes, facts=facts) is True
        for target in (after, '1.0.2'):
            assert gateway_start_established(home, target, homes=homes, facts=facts) is False
            assert gateway_launch_home(home, target, homes=homes, facts=facts) is None
            assert scheduler_start_established(home, target, homes=homes, facts=facts) is False
            assert scheduler_launch_home(home, target, homes=homes, facts=facts) is None

    check(call)


def _check_root_placement(homes, target):
    home = homes[-1]
    assert gateway_start_established(home, target, homes=homes) is None
    assert gateway_launch_home(home, target, homes=homes) is homes[0]


def test_root_placement_does_not_disprove_separate_gateway(tmp_path, check):
    _mirror(tmp_path, {'root': ROUTE})
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: true')
    _mirror(_named(tmp_path), {'named': ROUTE})
    check(lambda homes: _check_root_placement(homes, '0.21.3'))


def _named(tmp_path):
    named = tmp_path / 'profiles/worker'
    _file(named, 'SOUL.md', b'identity')
    return named


@pytest.mark.parametrize('layout', ['directory', 'schema', 'traversal', 'origin'])
def test_mutation_malformed_gateway_evidence(tmp_path, check, layout):
    if layout == 'directory':
        (tmp_path / 'state.db').mkdir()
        _mirror(tmp_path, {'key': ROUTE})
    elif layout == 'schema':
        _sql(tmp_path, OBLIGATIONS)
        _sql(tmp_path, 'PRAGMA writable_schema=ON; UPDATE sqlite_schema SET sql=\'CREATE TABLE x(\';')
    elif layout == 'traversal':
        _mirror(tmp_path, {'key': {**ROUTE, 'session_id': '..'}})
    else:
        _mirror(tmp_path, {'key': {**ROUTE, 'origin': {'platform': 'local'}}})
    _expect_gateway(check, '1.0.2', None, None)


def test_mutation_named_slot_without_soul(tmp_path, check):
    named = tmp_path / 'profiles/worker'
    _mirror(named, {'route': ROUTE})
    _status(named, {'desired_state': 'running'})
    _file(named, 'config.yaml', b'gateway: {standalone: true}')
    check(lambda homes: _check_named_gateway(homes, '1.0.2', S6, False))


def _check_named_gateway(homes, target, facts, expected):
    assert gateway_start_established(homes[-1], target, homes=homes, facts=facts) is expected
    assert gateway_launch_home(homes[-1], target, homes=homes, facts=facts) is None


@pytest.mark.parametrize('port', [b'65536', b'true'])
def test_mutation_listener_port_bounds(tmp_path, check, port):
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', b'gateway: {api_port: ' + port + b'}')
    _expect_gateway(check, '1.0.2', False, None)


@pytest.mark.parametrize(('setting', 'expected'), [('true', True), ('false', False)])
def test_mutation_competing_or_unresolved_gateway_owner(tmp_path, check, setting, expected):
    _mirror(tmp_path, {'route': ROUTE})
    named = _named(tmp_path)
    _mirror(named, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', f'multiplex_profiles: {setting}'.encode())
    facts = LaunchFacts(independent_homes=frozenset({'profile:worker'}))

    def call(homes):
        _check_named_gateway(homes, '1.0.2', facts, None)
        if expected:
            assert gateway_launch_home(homes[-1], '1.0.2', homes=homes) is homes[0]

    check(call)


def test_mutation_scheduler_uncertain_competing_owner(tmp_path, check):
    _sql(tmp_path, EXECUTIONS, 'cron/executions.db')
    _file(tmp_path, 'cron/ticker_heartbeat', b'1700000000.0')
    facts = LaunchFacts(desktop_home='root')

    def call(homes):
        assert scheduler_launch_home(homes[0], '1.0.2', homes=homes, facts=facts) is None

    check(call)


@pytest.mark.parametrize(('target', 'mode'), [
    ('1.0.2', 'off'), ('0.20.1', 'maybe'), ('0.20.1', 'unresolved'), ('0.21.4', 'ghost'),
])
def test_mutation_unestablished_mux_roster(tmp_path, check, target, mode):
    _mirror(tmp_path, {'route': ROUTE})
    if mode == 'ghost':
        _file(tmp_path, 'profiles/worker/cron/jobs.json', b'{}')
    else:
        _named(tmp_path)
    val = 'true' if mode in ('ghost', 'unresolved') else f'"{mode}"'
    _file(tmp_path, 'config.yaml', f'multiplex_profiles: {val}'.encode())
    if mode == 'unresolved':
        _file(tmp_path, '.env', b'GATEWAY_MULTIPLEX_PROFILES=${NOPE}\n')
    _expect_gateway(check, target, False if mode == 'ghost' else None, None)


def test_mutation_reserved_default_not_a_served_profile(tmp_path, check):
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: true')
    _file(tmp_path, 'profiles/default/SOUL.md', b'identity')
    _expect_gateway(check, '1.0.2', False, None)


def test_mutation_run_elsewhere_alias(tmp_path, check):
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: true')
    named = _named(tmp_path)
    (named.parent / 'alias').symlink_to(named, target_is_directory=True)
    _file(tmp_path, 'profiles_run_elsewhere/alias.json', b'{}')
    _expect_gateway(check, '1.0.2', False, None)


def test_mutation_string_false_is_not_standalone(tmp_path, check):
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: true')
    _file(_named(tmp_path), 'config.yaml', b'gateway: {standalone: "false"}')
    _expect_gateway(check, '1.0.2', None, 0)


def test_mutation_desktop_fleet_minimum_is_one_at_0213(tmp_path, check):
    _sql(tmp_path, EXECUTIONS, 'cron/executions.db')
    _file(tmp_path, 'cron/ticker_heartbeat', b'1700000000.0')
    _file(tmp_path, 'profiles/BadName/SOUL.md', b'identity')
    facts = LaunchFacts(gateway_ticker=False, desktop_home='profile:BadName')

    def call(homes):
        for target, selected in [('0.21.2', None), ('0.21.3', homes[-1])]:
            assert scheduler_launch_home(homes[0], target, homes=homes, facts=facts) is selected

    check(call)


def test_mutation_managed_gateway_mapping_ignores_list(tmp_path, check):
    _mirror(tmp_path, {'route': ROUTE})
    _named(tmp_path)
    _file(tmp_path, 'config.yaml', b'gateway: [1]')
    machine = Machine('linux', POSIX, lambda: datetime.now(UTC), UTC, lambda: '0' * 32,
                      1000, 'test', lambda _: 'ext4', (3, 53), True, True,
                      managed_file=lambda name: b'gateway: {a: 1}' if name == 'config.yaml' else None)

    def call(homes):
        assert gateway_launch_home(homes[-1], '1.0.2', homes=homes, machine=machine) is None

    check(call)


@pytest.mark.skipif(os.name == 'nt', reason='stored POSIX modes')  # chmod(0) leaves it readable there
@pytest.mark.parametrize('unreadable', ['directory', 'config'])
def test_mutation_fold_uncertain_running_child_is_not_veto(tmp_path, unreadable):
    _mirror(tmp_path, {'route': ROUTE})
    _status(tmp_path, {'desired_state': 'stopped'})
    named = _named(tmp_path)
    _status(named, {'desired_state': 'running'})
    _file(named, 'config.yaml', b'gateway: {standalone: false}')
    with readonly_views(discover(tmp_path)) as homes:
        path = named if unreadable == 'directory' else named / unreadable.replace('config', 'config.yaml')
        path.chmod(0)
        try:
            assert gateway_start_established(homes[0], '1.0.2', homes=homes, facts=S6) is None
        finally:
            path.chmod(0o700 if unreadable == 'directory' else 0o600)


def test_mutation_named_raw_and_typed_mux_disagree(tmp_path, check):
    named = _named(tmp_path)
    _mirror(named, {'route': ROUTE})
    _file(named, 'config.yaml', b'multiplex_profiles: null\ngateway: {multiplex_profiles: true}')
    facts = LaunchFacts(independent_homes=frozenset({'profile:worker'}))
    check(lambda homes: _check_named_gateway(homes, '1.0.2', facts, None))


@pytest.mark.parametrize(('marker', 'contents', 'before', 'after'), [
    ('ticker_heartbeat', b'1700000000.0 123', None, True),
    ('ticker_heartbeat', b'1.765e9', None, None),
    ('ticker_heartbeat', b'+1765000000.5', None, None),
    ('ticker_heartbeat', b'1_765_000_000.0', None, None),
    ('ticker_heartbeat', ('\u0661\u0667\u0666\u0665' + '\u0660' * 6 + '.0').encode(), None, None),
    ('ticker_heartbeat', b'1765000000', None, None),
    ('ticker_heartbeat', b' 1765000000.0', None, None),
    ('ticker_heartbeat', b'1765000000.0\n123', None, None),
    ('ticker_last_error', b'1765000000.0\r\nRuntimeError: x\r\n', None, None),  # no Windows Machine (LM3)
    ('ticker_heartbeat', b'1700000000.0 0', None, None),
    ('ticker_last_error', b'1700000000.0\n diagnostic \n', None, None),
    ('ticker_heartbeat', b'1700000000 x', None, None),
    ('ticker_heartbeat', b'0.0', None, None),
    ('ticker_heartbeat', b'-1', None, None),
    ('ticker_heartbeat', b'inf', None, None),
    ('ticker_last_error', b'1700000000\n', None, None),
    ('ticker_last_success', b'1700000000 123', None, None),
])
def test_mutation_ticker_marker_format(tmp_path, check, marker, contents, before, after):
    _sql(tmp_path, EXECUTIONS, 'cron/executions.db')
    _file(tmp_path, 'cron/' + marker, contents)

    def call(homes):
        facts = LaunchFacts(gateway_ticker=False, desktop_home='root')
        for target, expected in [('0.21.5', before), ('0.21.6', after)]:
            assert scheduler_start_established(homes[0], target, homes=homes, facts=facts) is expected

    check(call)


@pytest.mark.parametrize(('mode', 'expected'), [(0o100, None), (0o300, None), (0o400, None), (0o500, False)])
def test_elsewhere_listing_requires_read_and_search(tmp_path, mode, expected):
    _sql(tmp_path, OBLIGATIONS)
    _sql(tmp_path, EXECUTIONS, 'cron/executions.db')
    _file(tmp_path, 'cron/ticker_heartbeat', b'1765000000.5')
    _file(tmp_path, 'profiles_run_elsewhere/default.json', b'{}')
    folder = tmp_path / 'profiles_run_elsewhere'
    with readonly_views(discover(tmp_path)) as homes:
        folder.chmod(mode)
        try:
            assert gateway_start_established(homes[0], '1.0.2', homes=homes) is expected
            assert scheduler_start_established(homes[0], '1.0.2', homes=homes) is expected
        finally:
            folder.chmod(0o700)


@pytest.mark.parametrize('linked', [
    'state.db', 'cron', 'cron/executions.db', 'cron/ticker_heartbeat', 'sessions',
])
def test_linked_evidence_does_not_credit_another_home(tmp_path, check, linked):
    _sql(tmp_path, OBLIGATIONS)
    _sql(tmp_path, EXECUTIONS, 'cron/executions.db')
    _file(tmp_path, 'cron/ticker_heartbeat', b'1765000000.5')
    _mirror(tmp_path, {'route': ROUTE})
    named = _named(tmp_path)
    link = named / linked
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(tmp_path / linked, target_is_directory=(tmp_path / linked).is_dir())
    if linked == 'cron/executions.db':
        _file(named, 'cron/ticker_heartbeat', b'1765000000.5')
    if linked == 'cron/ticker_heartbeat':
        _sql(named, EXECUTIONS, 'cron/executions.db')
    facts = LaunchFacts(independent_homes=frozenset({'profile:worker'}))

    def call(homes):
        home = homes[-1]
        assert gateway_start_established(home, '0.21.3', homes=homes, facts=facts) is None
        assert scheduler_start_established(home, '0.21.3', homes=homes, facts=facts) is None

    check(call)


def test_ticker_clock_bound_is_injected(tmp_path, check):
    _sql(tmp_path, EXECUTIONS, 'cron/executions.db')
    _file(tmp_path, 'cron/ticker_heartbeat', b'1893456000.1')
    before = Machine('linux', POSIX, lambda: datetime(2030, 1, 1, tzinfo=UTC), UTC, lambda: '0' * 32,
                     1000, 'test', lambda _: 'ext4', (3, 53), True, True)
    after = replace(before, now=lambda: datetime(2030, 1, 2, tzinfo=UTC))

    def call(homes):
        for machine, expected in ((None, True), (before, None), (after, True)):
            assert scheduler_start_established(homes[0], '1.0.2', homes=homes, machine=machine) is expected

    check(call)


@pytest.mark.parametrize(('profile', 'identity', 'expected'), [
    ('x' * 64, 'dangling', True), ('x' * 65, 'dangling', False), ('worker', 'hidden', None),
])
def test_scheduler_profile_identity_boundary(tmp_path, profile, identity, expected):
    named = tmp_path / 'profiles' / profile
    _sql(named, EXECUTIONS, 'cron/executions.db')
    _file(named, 'cron/ticker_heartbeat', b'1765000000.5')
    (named / 'SOUL.md').symlink_to('absent')
    deleted = tmp_path / 'profiles/.deleted'
    if identity == 'hidden':
        _file(deleted, profile, b'')
        deleted.chmod(0)
    try:
        with readonly_views(discover(tmp_path)) as homes:
            h = next(v for v in homes if v.profile == profile)
            assert scheduler_start_established(h, '1.0.2', homes=homes) is expected
    finally:
        if identity == 'hidden':
            deleted.chmod(0o700)


def test_gateway_foreground_selection_does_not_need_s6(tmp_path, check):
    _mirror(_named(tmp_path), {'entry': ROUTE})
    facts = LaunchFacts(foreground_home='profile:worker')

    def call(homes):
        assert gateway_start_established(homes[-1], '0.21.3', homes=homes, facts=facts) is True

    check(call)


@pytest.mark.parametrize('target', TARGETS)
def test_owner_read_bit_not_other_read_bit(tmp_path, target):
    _sql(tmp_path, OBLIGATIONS)
    store = tmp_path / 'state.db'
    store.chmod(0o044)
    try:
        with readonly_views(discover(tmp_path)) as homes:
            assert gateway_start_established(homes[0], target, homes=homes) is None
    finally:
        store.chmod(0o600)


def test_scope_cannot_be_mutated_or_used_with_reopened_view(tmp_path):
    _mirror(tmp_path, {'entry': ROUTE})
    with readonly_views(discover(tmp_path)) as homes, readonly_views(discover(tmp_path)) as other:
        scope = launch.resolve_launch_scope(homes, '0.21.3')
        with pytest.raises(TypeError):
            scope._answers['root'] = None
        with pytest.raises(AttributeError):
            scope._answers = {}
        with pytest.raises(ValueError, match='requested view'):
            scope.gateway_start_established(other[0])


@pytest.mark.parametrize(('target', 'method'), [('0.20.1', 'clone-all'), ('0.21.1', 'clone-all'),
                                                ('1.0.2', 'export-import'), ('1.0.2', 'backup-restore')])
def test_owned_scheduler_evidence_survives_whole_home_copy(tmp_path, check, target, method):
    from shutil import copytree

    source = _named(tmp_path)
    _sql(source, EXECUTIONS, 'cron/executions.db')
    _file(source, 'cron/ticker_heartbeat', b'1765000000.5')
    copied = source.parent / method
    copytree(source, copied)

    def call(homes):
        home = next(h for h in homes if h.profile == method)
        assert scheduler_start_established(home, target, homes=homes) is True
        assert scheduler_launch_home(home, target, homes=homes) is None

    check(call)


# Owner ruling LAUNCH-ENV = A: the target starts with the stock (known-empty) environment unless
# launch overrides are declared; its home's `.env` layer still applies (gateway.md "Topology").
_PORT_REF = b'gateway:\n  api_port: "${HERMES_API_PORT}"'


def _declaring(machine, settings):
    def hermes_env(name):
        if name in settings:
            return settings[name]
        if not name.startswith('HERMES_'):
            raise ValueError(f'not a declared launch setting: {name}')
        return None
    return replace(machine, hermes_env=hermes_env)


@pytest.mark.parametrize('target', ['1.0.1', '1.0.2'])
@pytest.mark.parametrize('machine', [None, 'stock'])
def test_stock_launch_environment_establishes_root_gateway(tmp_path, check, target, machine):
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: true')
    _named(tmp_path)
    chosen = _LINUX if machine == 'stock' else None

    def call(homes):
        root, named = homes
        scope = launch.resolve_launch_scope(homes, target, machine=chosen)
        assert (scope.gateway_start_established(root), scope.gateway_launch_home(root)) == (True, root)
        assert scope.gateway_launch_home(named) is root  # no override of the stored explicit multiplex

    check(call)


@pytest.mark.parametrize(('settings', 'expected'), [
    ({}, None),  # a config reference nothing declares stays unknown (Q5), never the literal
    ({'HERMES_API_PORT': '8080'}, True), ({'HERMES_API_PORT': '70000'}, False),
])
@pytest.mark.parametrize('target', ['1.0.1', '1.0.2'])
def test_declared_launch_setting_decides_a_config_reference(tmp_path, check, settings, expected, target):
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', _PORT_REF)
    machine = _declaring(_LINUX, settings)

    def call(homes):
        assert gateway_start_established(homes[0], target, homes=homes, machine=machine) is expected
        assert gateway_start_established(homes[0], target, homes=homes) is None  # no Machine: stock

    check(call)


@pytest.mark.parametrize(('declared', 'dotenv', 'served'), [
    (None, None, True), ('false', None, False), ('true', None, True),
    ('false', b'GATEWAY_MULTIPLEX_PROFILES=true', True),  # the home's .env layer overrides the launch
    (None, b'GATEWAY_MULTIPLEX_PROFILES=false', False),
])
def test_declared_multiplex_override_changes_the_named_placement(tmp_path, check, declared, dotenv, served):
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: true')
    if dotenv is not None:
        _file(tmp_path, '.env', dotenv)
    _named(tmp_path)
    machine = _declaring(_LINUX, {} if declared is None else {'GATEWAY_MULTIPLEX_PROFILES': declared})

    def call(homes):
        root, named = homes
        assert gateway_start_established(root, '0.21.3', homes=homes, machine=machine) is True
        owner = gateway_launch_home(named, '0.21.3', homes=homes, machine=machine)
        assert owner is (root if served else None)

    check(call)


_MUX_REF = b'GATEWAY_MULTIPLEX_PROFILES=${GATEWAY_MULTIPLEX_PROFILES:-true}'


@pytest.mark.parametrize(('declared', 'local', 'admin', 'served'), [
    ({}, None, None, True),  # stock: no declaration, no dotenv; the stored multiplex stands
    ({'GATEWAY_MULTIPLEX_PROFILES': 'false'}, None, None, False),  # the declaration alone
    ({}, _MUX_REF, None, True),  # nothing declared: the expression takes its fallback
    ({'GATEWAY_MULTIPLEX_PROFILES': 'false'}, _MUX_REF, None, False),  # expands the declaration
    ({'GATEWAY_MULTIPLEX_PROFILES': 'false'}, None, _MUX_REF, False),  # ... in the managed layer too
    ({'GATEWAY_MULTIPLEX_PROFILES': 'false'}, b'GATEWAY_MULTIPLEX_PROFILES=true', None, True),  # literal wins
    ({'GATEWAY_MULTIPLEX_PROFILES': 'false'}, None, b'GATEWAY_MULTIPLEX_PROFILES=true', True),
    ({'GATEWAY_MULTIPLEX_PROFILES': 'false'}, _MUX_REF, b'GATEWAY_MULTIPLEX_PROFILES=true', True),
    ({'GATEWAY_MULTIPLEX_PROFILES': 'false'}, b'GATEWAY_MULTIPLEX_PROFILES=true',
     b'GATEWAY_MULTIPLEX_PROFILES=${GATEWAY_MULTIPLEX_PROFILES}', True),  # managed sees the home layer
    # Any declared name is part of the initial environment, not only HERMES_* or the decision key.
    ({'MUX_SOURCE': 'false'}, b'GATEWAY_MULTIPLEX_PROFILES=${MUX_SOURCE:-true}', None, False),
    ({}, b'GATEWAY_MULTIPLEX_PROFILES=${MUX_SOURCE:-true}', None, True),
    ({'MUX_SOURCE': 'false'}, b'MUX_SOURCE=true\nGATEWAY_MULTIPLEX_PROFILES=${MUX_SOURCE:-false}', None,
     True),  # an earlier literal line of the layer beats the declaration
])
@pytest.mark.parametrize('target', ['0.21.3', '1.0.2'])
def test_declared_launch_values_precede_dotenv_interpolation(
    tmp_path, check, declared, local, admin, served, target,
):
    """LM-ENV-01: declared launch values are the process environment the dotenv layers expand
    against (v1.0.2 dotenv_parser.py:61-102, env_loader.py:621-640), never a post-read backfill."""
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: true')
    if local is not None:
        _file(tmp_path, '.env', local)
    _named(tmp_path)
    managed = replace(_LINUX, managed_file=lambda name: admin if name == '.env' else None)
    machine = _declaring(managed, declared)

    def call(homes):
        root, named = homes
        assert gateway_start_established(root, target, homes=homes, machine=machine) is True
        owner = gateway_launch_home(named, target, homes=homes, machine=machine)
        assert owner is (root if served else None)
        scope = launch.resolve_launch_scope(homes, target, machine=machine)
        assert scope.gateway_launch_home(named) is (root if served else None)

    check(call)


@pytest.mark.parametrize('layer', ['home', 'managed'])
@pytest.mark.parametrize(('family', 'platform', 'key', 'served'), [
    # LM-ENV-02: the Windows launch environment holds `MUX_SOURCE`; the dotenv lookup is
    # exact-case (v1.0.2 env_loader.py:422-425,630-651, dotenv_parser.py:79-102), so the lower-case
    # reference takes its `false` fallback and, with the implicit preflight blocked, the named
    # profile keeps its own gateway (v1.0.2 gateway/config.py:47-65,864-873).
    ('win32', WINDOWS, 'mux_source', False),
    ('win32', WINDOWS, 'MUX_SOURCE', True),  # the upper-case control reads the declaration
    ('linux', POSIX, 'mux_source', False),
    ('linux', POSIX, 'MUX_SOURCE', True),
])
def test_windows_dotenv_reference_is_exact_case(tmp_path, check, layer, family, platform, key, served):
    raw = f'GATEWAY_MULTIPLEX_PROFILES=${{{key}:-false}}\n'.encode()
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: true')
    if layer == 'home':
        _file(tmp_path, '.env', raw)
    _named(tmp_path)
    base = replace(_LINUX, family=family, platform=platform,
                   managed_file=lambda name: raw if layer == 'managed' and name == '.env' else None)
    machine = _declaring(base, {'MUX_SOURCE': 'true'})
    facts = LaunchFacts(implicit_blocked=True)

    def call(homes):
        root, named = homes
        scope = launch.resolve_launch_scope(homes, '1.0.2', machine=machine, facts=facts)
        assert scope.gateway_start_established(root) is True
        assert scope.gateway_launch_home(named) is (root if served else None)

    check(call)


@pytest.mark.parametrize(('local', 'served'), [
    # An earlier exact-case line of the same layer is what the lower-case reference can see.
    (b'mux_source=true\nGATEWAY_MULTIPLEX_PROFILES=${mux_source:-false}\n', True),
    (b'Mux_Source=true\nGATEWAY_MULTIPLEX_PROFILES=${mux_source:-false}\n', False),
])
def test_windows_earlier_exact_case_line_supplies_the_reference(tmp_path, check, local, served):
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: true')
    _file(tmp_path, '.env', local)
    _named(tmp_path)
    machine = _declaring(replace(_LINUX, family='win32', platform=WINDOWS), {})
    facts = LaunchFacts(implicit_blocked=True)

    def call(homes):
        root, named = homes
        scope = launch.resolve_launch_scope(homes, '1.0.2', machine=machine, facts=facts)
        assert scope.gateway_launch_home(named) is (root if served else None)

    check(call)


class _ScopedMachine:
    """The machine-facts Machine shape: `scoped(home_id, target)` binds per-home/target settings."""

    def __init__(self, machine, table):
        self.machine, self.table = machine, table

    def __getattr__(self, name):
        return getattr(self.machine, name)

    def scoped(self, home, target):
        return _declaring(self.machine, self.table.get((home, target), {}))


def test_launch_settings_are_read_for_the_home_and_target(tmp_path, check):
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', _PORT_REF)
    machine = _ScopedMachine(_LINUX, {('root', '1.0.2'): {'HERMES_API_PORT': '8080'},
                                      ('root', '1.0.1'): {'HERMES_API_PORT': '0x50'}})

    def call(homes):
        assert gateway_start_established(homes[0], '1.0.2', homes=homes, machine=machine) is True
        assert gateway_start_established(homes[0], '1.0.1', homes=homes, machine=machine) is False

    check(call)


def test_upgrader_process_environment_is_not_a_launch_declaration(tmp_path, check, monkeypatch):
    from hermes_upgrade.passes import machine as machine_module

    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', _PORT_REF)
    monkeypatch.setenv('HERMES_API_PORT', '8080')
    ambient = replace(_LINUX, hermes_env=machine_module._hermes_env)

    def call(homes):
        assert gateway_start_established(homes[0], '1.0.2', homes=homes, machine=ambient) is None

    check(call)


def test_self_referencing_config_is_unknown_not_an_error(tmp_path, check):
    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', b'a: &x [*x]')
    _expect_gateway(check, '1.0.2', None, None)


def test_scope_rejects_wrong_target_and_changed_inputs(tmp_path):
    from hermes_upgrade.passes.launch import resolve_launch_scope

    _mirror(tmp_path, {'route': ROUTE})
    with readonly_views(discover(tmp_path)) as homes:
        scope = resolve_launch_scope(homes, '0.23.4')
        assert scope.gateway_start_established(homes[0], target='0.23.4') is True
        with pytest.raises(ValueError, match='target'):
            scope.gateway_start_established(homes[0], target='0.23.3')
        scope.validate('0.23.4')
        _file(tmp_path, 'profiles_run_elsewhere/default.json', b'{}')
        with pytest.raises(ValueError, match='changed'):
            scope.validate('0.23.4')
        with pytest.raises(ValueError, match='changed'):
            scope.gateway_start_established(homes[0], target='0.23.4')


def test_resolve_launch_scope_reuses_immutable_answers_without_more_reads(tmp_path, check, monkeypatch):
    from hermes_upgrade.passes.launch import resolve_launch_scope

    _mirror(tmp_path, {'route': ROUTE})
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: true')
    _named(tmp_path)

    def no_reads(*args, **kwargs):
        pytest.fail('answering from a resolved scope must not read the home')

    def call(homes):
        root, named = homes
        scope = resolve_launch_scope(tuple(reversed(homes)), '1.0.2')
        with monkeypatch.context() as patch:
            patch.setattr(View, 'info', no_reads)
            patch.setattr(View, 'store_reader', no_reads)
            assert scope.gateway_start_established(root) is True
            assert scope.gateway_start_established(named) is None
            assert scope.gateway_launch_home(named) is root
            assert scope.scheduler_start_established(named) is None
            assert scope.scheduler_launch_home(named) is None
            assert scope.gateway_launch_home(named) is root
        with pytest.raises(AttributeError):
            scope.answers = {}
        with pytest.raises(ValueError, match='complete installation'):
            resolve_launch_scope((root,), '1.0.2')

    check(call)


@pytest.mark.parametrize(('target', 'expected'), [('0.21.3', False), ('0.21.4', None), ('1.0.2', None)])
def test_gateway_cron_roster_is_not_adapter_roster_after_cutover(tmp_path, check, target, expected):
    _mirror(tmp_path, {'route': ROUTE})
    _status(tmp_path, {'desired_state': 'running'})
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: false')
    named = _named(tmp_path)
    _sql(named, EXECUTIONS, 'cron/executions.db')
    _file(named, 'cron/ticker_heartbeat', b'1700000000.0')
    _status(named, {'desired_state': 'stopped'})
    facts = replace(S6, gateway_ticker=True, desktop_home=False, implicit_blocked=True)

    def call(homes):
        assert gateway_launch_home(homes[-1], target, homes=homes, facts=facts) is None
        assert scheduler_start_established(homes[-1], target, homes=homes, facts=facts) is expected

    check(call)


@pytest.mark.parametrize('target', ['0.23.3', '0.23.4', '1.0.0', '1.0.2'])
def test_scheduler_launch_home_history_does_not_establish_owner(tmp_path, check, target):
    _mirror(tmp_path, {'route': ROUTE})
    _sql(tmp_path, EXECUTIONS, 'cron/executions.db')
    _file(tmp_path, 'cron/ticker_heartbeat', b'1700000000.0')
    _file(tmp_path, 'cron/jobs.json', b'{"jobs":[]}')
    _file(tmp_path, 'config.yaml', b'cron: {enabled: false}\n')  # not a tagged ticker switch
    _file(tmp_path, '.env', b'HERMES_CRON_TIMEOUT=0\n')

    def call(homes):
        home = homes[0]
        for facts, start, owner in (
            (LaunchFacts(), True, None),
            (LaunchFacts(gateway_ticker=False), True, None),
            (LaunchFacts(desktop_home=False), True, None),
            (LaunchFacts(gateway_ticker=False, desktop_home=False), False, None),
            (LaunchFacts(gateway_ticker=True, desktop_home=False), True, home),
            (LaunchFacts(gateway_ticker=False, desktop_home='root'), True, home),
            (LaunchFacts(gateway_ticker=True, desktop_home='root'), True, home),
        ):
            assert scheduler_launch_home(home, target, homes=homes, facts=facts) is owner
            assert scheduler_start_established(home, target, homes=homes, facts=facts) is start

    check(call)
    _file(tmp_path, 'profiles_run_elsewhere/default.json', b'{}')

    def elsewhere(homes):
        home = homes[0]
        expected = target == '0.23.3'
        assert scheduler_launch_home(home, target, homes=homes) is None
        assert scheduler_start_established(home, target, homes=homes) is expected
        facts = LaunchFacts(gateway_ticker=False, desktop_home='root')
        assert scheduler_start_established(home, target, homes=homes, facts=facts) is expected
        assert scheduler_launch_home(home, target, homes=homes, facts=facts) is (home if expected else None)

    check(elsewhere)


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


# Ruling L2-3: the four answers of one home never contradict each other, over generated installations
# (a reduced form of launch review 2's Part B corpus: root and named evidence kinds, stored vetoes, topology
# flags, scheduler evidence and supplied launch facts at the boundary releases).
_EDGES = ('0.20.1', '0.20.6', '0.21.0', '0.21.4', '0.21.6', '0.22.1', '0.23.4', '1.0.2')
_KINDS = ('live', 'tombstone', 'ghost', 'standalone', 'parked', 'stopped', 'running')
_EVIDENCE = ('none', 'mirror', 'obligations', 'routing')
_FACTS = (
    LaunchFacts(),
    LaunchFacts(independent_homes=frozenset({'profile:p1'})),
    LaunchFacts(independent_homes=frozenset({'profile:p1', 'profile:p2', 'profile:p3'})),
    S6,
    LaunchFacts(supervised=True, supervisor_multiplex=True, foreground_home=False),
    LaunchFacts(supervised=True, supervisor_multiplex=None, foreground_home=None),
    LaunchFacts(supervised=True, foreground_home='profile:p1', supervisor_multiplex=False),
    LaunchFacts(supervised=False, foreground_home='profile:p2'),
    LaunchFacts(implicit_blocked=False, independent_homes=frozenset({'profile:p2'})),
    LaunchFacts(gateway_ticker=True, desktop_home=False),
    LaunchFacts(gateway_ticker=False, desktop_home='root'),
    LaunchFacts(gateway_ticker=True, desktop_home='profile:p1'),
)


def _evidence(home, kind):
    if kind == 'mirror':
        _mirror(home, {'route': ROUTE})
    elif kind == 'obligations':
        _sql(home, OBLIGATIONS)
    elif kind == 'routing':
        _sql(home, ROUTING + ROW)


def _ticker(home):
    _sql(home, EXECUTIONS, 'cron/executions.db')
    _file(home, 'cron/ticker_heartbeat', b'1765000000.123456')


def _generated_installation(root, rng):
    _evidence(root, rng.choice(_EVIDENCE))
    if rng.random() < .3:
        _file(root, 'config.yaml', b'multiplex_profiles: true\n')
    if rng.random() < .4:
        _ticker(root)
    kinds = {}
    for name in rng.sample(['p1', 'p2', 'p3'], rng.randint(0, 3)):
        kind = kinds[name] = rng.choice(_KINDS)
        home = root / 'profiles' / name
        if kind == 'ghost':
            _file(home, 'cron/notes', b'')  # a directory without any identity file
            _evidence(home, rng.choice(('none', 'mirror')))  # state.db would be an identity file
        else:
            _file(home, 'SOUL.md', b'identity')
            _evidence(home, rng.choice(_EVIDENCE))
        if kind == 'tombstone':
            _file(root, f'profiles/.deleted/{name}', b'')
        elif kind == 'standalone':
            _file(home, 'config.yaml', b'gateway:\n  standalone: true\n')
        elif kind == 'parked':
            _file(home, 'gateway.parked', b'')
        elif kind in ('stopped', 'running'):
            _status(home, {'desired_state': kind})
        if rng.random() < .4:
            _ticker(home)
    return kinds


def _vetoed(kind, target):
    index = RELEASES.index(target)
    return ((kind == 'tombstone' and index >= RELEASES.index('0.21.0'))
            or (kind == 'ghost' and index >= RELEASES.index('0.21.4')))


@pytest.mark.parametrize('target', _EDGES)
def test_four_answers_of_one_home_agree(tmp_path, monkeypatch, target):
    rng = random.Random(f'launch-consistency-{target}')
    for i in range(24):
        root = tmp_path / str(i)
        root.mkdir()
        kinds = _generated_installation(root, rng)
        facts = rng.choice(_FACTS)
        before = _snapshot(root)
        with readonly_views(discover(root)) as homes:
            scope = launch.resolve_launch_scope(homes, target, facts=facts)
            top = next(h for h in homes if h.is_root)
            for home in homes:
                start, place = scope.gateway_start_established(home), scope.gateway_launch_home(home)
                ticked, owner = scope.scheduler_start_established(home), scope.scheduler_launch_home(home)
                where = i, home.id, kinds, facts
                if start is True:
                    assert place is home, where
                elif place is not None:  # only a proved root serving a named profile places it elsewhere
                    assert not home.is_root and place is top, where
                    assert scope.gateway_start_established(top) is True, where
                if owner is not None:
                    assert ticked is True, where
                if _vetoed(kinds.get(home.profile), target):
                    assert (start, place, owner) == (False, None, None) and ticked is not True, where
            probe = homes[-1]
            assert (
                gateway_start_established(probe, target, homes=homes, facts=facts),
                gateway_launch_home(probe, target, homes=homes, facts=facts),
                scheduler_start_established(probe, target, homes=homes, facts=facts),
                scheduler_launch_home(probe, target, homes=homes, facts=facts),
            ) == (
                scope.gateway_start_established(probe), scope.gateway_launch_home(probe),
                scope.scheduler_start_established(probe), scope.scheduler_launch_home(probe),
            )
        assert _snapshot(root) == before


# LM1: the run-elsewhere veto follows every reading of the home that the tagged reader consults
# (v0.23.4 and v1.0.2:hermes_cli/profiles_run_elsewhere.py:222-293): the home as written
# (<root>/profiles/<name>) and as resolved, and any marked name of those roots that is the same directory.
_TICKER_AT_P = LaunchFacts(gateway_ticker=False, desktop_home='profile:p')


def _live_home(home):
    _file(home, 'SOUL.md', b'identity')
    _mirror(home, {'route': ROUTE})
    _sql(home, EXECUTIONS, 'cron/executions.db')
    _file(home, 'cron/ticker_heartbeat', b'1765000000.5')


def _symlink(link, target):
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, 'winerror', None) == 1314:  # standard Windows user: no symlink privilege
            pytest.skip('creating a directory symlink needs the Windows symlink privilege')
        raise


def _veto_installation(base, layout, marked):
    root = base / 'home'
    (root / 'profiles').mkdir(parents=True)
    alias = root / 'profiles' / 'p'
    if layout == 'root-alias':  # profiles/p is the root directory itself
        _live_home(root)
        _symlink(alias, root)
        marker = root
    elif layout == 'resolved-default':  # profiles/p leads to a non-profile directory of the root
        _live_home(root / 'alternate')
        _symlink(alias, root / 'alternate')
        marker = root / 'alternate'
    else:  # 'outside': profiles/p leads to profile q of another root, whose marker folder is not admitted
        _live_home(base / 'other' / 'profiles' / 'q')
        _symlink(alias, base / 'other' / 'profiles' / 'q')
        marker = base / 'other'
    if marked:
        name = 'q' if layout == 'outside' else 'default'
        _file(marker, f'profiles_run_elsewhere/{name}.json', b'{}')
    return root


def _answers(scope, home):
    gateway, scheduler = scope.gateway_launch_home(home), scope.scheduler_launch_home(home)
    return (scope.gateway_start_established(home), gateway and gateway.id,
            scope.scheduler_start_established(home), scheduler and scheduler.id)


@pytest.mark.parametrize('target', ['0.23.3', '0.23.4', '1.0.2'])
@pytest.mark.parametrize('layout', ['root-alias', 'resolved-default', 'outside'])
@pytest.mark.parametrize('marked', [False, True])
def test_run_elsewhere_veto_follows_written_and_resolved_home(tmp_path, monkeypatch, target, layout, marked):
    root = _veto_installation(tmp_path, layout, marked)
    before = _snapshot(tmp_path)
    with readonly_views(discover(root)) as homes:
        home = next(h for h in homes if h.profile == 'p')
        scope = launch.resolve_launch_scope(homes, target, facts=_TICKER_AT_P)
        answers = _answers(scope, home)
    assert _snapshot(tmp_path) == before
    if target == '0.23.3':
        assert answers[2] is True  # no veto before the cutover
    elif marked and layout != 'outside':
        assert answers == (False, None, False, None)
    elif layout == 'outside':
        # Another root's marker folder decides; neither a veto nor its absence is proved here.
        assert answers == (None, None, None, None)
    else:
        assert answers[2] is True


@pytest.mark.parametrize('target', ['0.23.4', '1.0.2'])
def test_run_elsewhere_marker_of_alias_vetoes_its_directory_under_any_name(tmp_path, check, target):
    _live_home(tmp_path)
    (tmp_path / 'profiles').mkdir()
    _symlink(tmp_path / 'profiles' / 'p', tmp_path)
    _file(tmp_path, 'profiles_run_elsewhere/p.json', b'{}')

    def call(homes):
        for home in homes:  # the root directory is marked under its name p, so both names are down
            scope = launch.resolve_launch_scope(homes, target, facts=_TICKER_AT_P)
            assert _answers(scope, home) == (False, None, False, None), home.id

    check(call)


@pytest.mark.skipif(os.name == 'nt', reason='stored POSIX modes')
@pytest.mark.parametrize('mode', [0o100, 0o300])
def test_unlistable_resolved_marker_folder_is_unknown(tmp_path, monkeypatch, mode):
    root = _veto_installation(tmp_path, 'resolved-default', marked=True)
    folder = root / 'alternate' / 'profiles_run_elsewhere'
    with readonly_views(discover(root)) as homes:
        home = next(h for h in homes if h.profile == 'p')
        folder.chmod(mode)
        try:
            scope = launch.resolve_launch_scope(homes, '1.0.2', facts=_TICKER_AT_P)
        finally:
            folder.chmod(0o700)
        assert _answers(scope, home) == (None, None, None, None)
        assert scope.gateway_start_established(homes[0]) is None  # the root has no evidence of its own


def test_scope_fingerprints_the_resolved_marker_folder(tmp_path, monkeypatch):
    root = _veto_installation(tmp_path, 'resolved-default', marked=False)
    with readonly_views(discover(root)) as homes:
        home = next(h for h in homes if h.profile == 'p')
        scope = launch.resolve_launch_scope(homes, '1.0.2', facts=_TICKER_AT_P)
        assert scope.scheduler_start_established(home, target='1.0.2') is True
        _file(root / 'alternate', 'profiles_run_elsewhere/default.json', b'{}')
        with pytest.raises(ValueError, match='changed'):
            scope.validate('1.0.2')
        fresh = launch.resolve_launch_scope(homes, '1.0.2', facts=_TICKER_AT_P)
        assert _answers(fresh, home) == (False, None, False, None)


# LM2: a ledger table counts by its tagged identifying columns, not by its name. Every carried
# declaration is admitted (extra and later optional columns too); a name with fewer columns is not.
_EXECUTIONS_0211 = EXECUTIONS.replace(
    "'unknown')),", "'unknown')), handoff_pending INTEGER NOT NULL DEFAULT 0, handoff_started_at REAL,")
_EXECUTIONS_0226 = _EXECUTIONS_0211.replace("'unknown'))", "'unknown','cancelled','missed'))")
_INCIDENTS_0214 = INCIDENTS.replace('acked_at TEXT,', 'acked_at TEXT, alerted_at TEXT,')
_OBLIGATIONS_0206 = OBLIGATIONS.replace('last_error TEXT)', 'last_error TEXT, adapter_profile TEXT)')


def _without(ddl, column):
    table = ddl.split(';')[0]
    narrowed = re.sub(rf'(?<=[(\s]){column} [A-Z ]+,\s*', '', table, count=1)
    assert narrowed != table
    return narrowed


@pytest.mark.parametrize(('ddl', 'expected'), [
    (EXECUTIONS, True), (_EXECUTIONS_0211, True), (_EXECUTIONS_0226, True),
    (EXECUTIONS.split(';')[0], True),  # indexes are not part of recognition
    (EXECUTIONS.replace('error TEXT)', 'error TEXT, progress_at TEXT, local_extra TEXT)'), True),
    ('CREATE TABLE executions (unrelated TEXT)', None),
    ('CREATE TABLE executions (id TEXT PRIMARY KEY)', None),
    (_without(EXECUTIONS, 'claimed_at'), None), (_without(_EXECUTIONS_0226, 'process_id'), None),
    ('CREATE VIEW executions AS SELECT 1 AS id', None),
])
@pytest.mark.parametrize('target', ['0.20.1', '0.21.6', '1.0.2'])
def test_execution_ledger_needs_tagged_identifying_columns(tmp_path, check, ddl, expected, target):
    _sql(tmp_path, ddl, 'cron/executions.db')
    _file(tmp_path, 'cron/ticker_heartbeat', b'1765000000.5')
    check(lambda homes: _check_scheduler(homes, target, expected))


def _check_scheduler(homes, target, expected):
    facts = LaunchFacts(gateway_ticker=False, desktop_home='root')
    assert scheduler_start_established(homes[0], target, homes=homes, facts=facts) is expected


@pytest.mark.parametrize(('ddl', 'expected'), [
    (INCIDENTS, True), (_INCIDENTS_0214, True),
    ('CREATE TABLE cron_incidents (id TEXT PRIMARY KEY)', None), (_without(INCIDENTS, 'error_sig'), None),
])
@pytest.mark.parametrize('target', ['0.20.6', '1.0.2'])
def test_incident_only_ledger_needs_tagged_identifying_columns(tmp_path, check, ddl, expected, target):
    _sql(tmp_path, ddl, 'cron/executions.db')
    _file(tmp_path, 'cron/ticker_heartbeat', b'1765000000.5')
    check(lambda homes: _check_scheduler(homes, target, expected))


@pytest.mark.parametrize(('ddl', 'expected'), [
    (OBLIGATIONS, True), (_OBLIGATIONS_0206, True),
    ('CREATE TABLE delivery_obligations (unrelated TEXT)', None),
    ('CREATE TABLE delivery_obligations (id TEXT PRIMARY KEY)', None),
    (_without(OBLIGATIONS, 'chat_id'), None),
])
@pytest.mark.parametrize('target', ['0.20.1', '0.21.0'])
def test_obligations_ledger_needs_tagged_identifying_columns(tmp_path, check, ddl, expected, target):
    _sql(tmp_path, ddl)
    _expect_gateway(check, target, expected, 0 if expected else None)


# LM3: the tagged error marker is written through a text stream without newline= (v2026.8.13:
# cron/jobs.py:1005-1014; v1.0.2:cron/jobs.py:1272-1279,1348-1351), so Windows stores CRLF.
_LINUX = Machine('linux', POSIX, lambda: datetime(2026, 12, 1, tzinfo=UTC), UTC, lambda: '0' * 32,
                 1000, 'test', lambda _: 'ext4', (3, 53), True, True)
_WIN = replace(_LINUX, family='win32', platform=WINDOWS)


@pytest.mark.parametrize(('contents', 'linux', 'windows'), [
    (b'1760000000.5\nOSError: first\nsecond\n', True, True),
    (b'1760000000.5\r\nOSError: first\r\nsecond\r\n', None, True),
    (b'1760000000.5\r\nOSError: x\r\n', None, True),
    (b'1760000000.5\r\nOSError: first', None, None),  # truncated
    (b'1760000000.5\r\nOSError: first\nsecond\r\n', None, None),  # bare LF is not that writer's output
    (b'1760000000.5\r\nOSError: first\r\r\n', None, None),
    # A diagnostic that itself holds CRLF, as each platform's text writer stores it (LM3 round 2).
    (b'1760000000.5\nOSError: first\r\nsecond\n', True, True),  # POSIX writer; read as LF on Windows too
    (b'1760000000.5\r\nOSError: first\r\r\nsecond\r\n', None, True),  # Windows writer
    (b'1760000000.5\r\nOSError: a\rb\r\n', None, True), (b'1760000000.5\nOSError: a\rb\n', True, True),
    (b'1760000000.5\nOSError: first\r\n', None, None),  # LF frame, diagnostic not trimmed: mixed
    (b'1760000000.5\r\nOSError: first\r\r\nsecond\n', None, None),  # untranslated final frame
    (b'1760000000.5\r\n\rOSError\r\n', None, None),  # leading CR is untrimmed whitespace
    (b'1760000000.5\r\n OSError \r\n', None, None),  # trimmed message rule kept
    (b'1760000000.5 57\r\nOSError: x\r\n', None, None),
    (b'9999999999.5\r\nOSError: x\r\n', None, None),  # later than the injected clock
])
@pytest.mark.parametrize('target', ['0.20.1', '0.21.5', '0.21.6', '1.0.2'])
def test_error_marker_honours_the_platform_text_line_ending(
    tmp_path, check, contents, linux, windows, target,
):
    _sql(tmp_path, EXECUTIONS, 'cron/executions.db')
    _file(tmp_path, 'cron/ticker_last_error', contents)

    def call(homes):
        facts = LaunchFacts(gateway_ticker=False, desktop_home='root')
        for machine, expected in ((None, linux), (_LINUX, linux), (_WIN, windows)):
            got = scheduler_start_established(homes[0], target, homes=homes, machine=machine, facts=facts)
            assert got is expected, machine and machine.family

    check(call)


# LM1 round 2: a resolved reading whose root is another admitted home (here profile q holds the
# directory profile p links to) is read through that home's recorded view, not reported unknown.
def _nested_alias(base, marked):
    root = base / 'home'
    inner = root / 'profiles' / 'q' / 'profiles' / 'inner'
    _live_home(inner)
    _file(inner, 'config.yaml', b'gateway: {standalone: true}')
    _symlink(root / 'profiles' / 'p', inner)
    if marked:
        _file(root / 'profiles' / 'q', 'profiles_run_elsewhere/inner.json', b'{}')
    return root


_FOREGROUND_P = LaunchFacts(foreground_home='profile:p')


@pytest.mark.parametrize('target', ['0.23.4', '1.0.2'])
@pytest.mark.parametrize('marked', [False, True])
def test_marker_folder_of_another_admitted_home_is_read(tmp_path, target, marked):
    root = _nested_alias(tmp_path, marked)
    before = _snapshot(tmp_path)
    with readonly_views(discover(root)) as homes:
        assert [h.id for h in homes] == ['root', 'profile:p', 'profile:q']
        scope = launch.resolve_launch_scope(homes, target, facts=_FOREGROUND_P)
        scope.validate(target)
        answers = _answers(scope, homes[1])
    assert _snapshot(tmp_path) == before
    assert answers == ((False, None, False, None) if marked else (True, 'profile:p', True, None))


def test_marker_folder_of_another_admitted_home_is_fingerprinted(tmp_path):
    root = _nested_alias(tmp_path, marked=False)
    with readonly_views(discover(root)) as homes:
        scope = launch.resolve_launch_scope(homes, '1.0.2', facts=_FOREGROUND_P)
        assert _answers(scope, homes[1]) == (True, 'profile:p', True, None)
        _file(root / 'profiles' / 'q', 'profiles_run_elsewhere/inner.json', b'{}')
        with pytest.raises(ValueError, match='changed'):
            scope.validate('1.0.2')
        with pytest.raises(ValueError, match='changed'):
            scope.gateway_start_established(homes[1], target='1.0.2')
        fresh = launch.resolve_launch_scope(homes, '1.0.2', facts=_FOREGROUND_P)
        assert _answers(fresh, homes[1]) == (False, None, False, None)


@pytest.mark.skipif(os.name == 'nt', reason='stored POSIX modes')
def test_unlistable_marker_folder_of_another_admitted_home_is_unknown(tmp_path):
    root = _nested_alias(tmp_path, marked=True)
    folder = root / 'profiles' / 'q' / 'profiles_run_elsewhere'
    with readonly_views(discover(root)) as homes:
        folder.chmod(0o100)
        try:
            scope = launch.resolve_launch_scope(homes, '1.0.2', facts=_FOREGROUND_P)
        finally:
            folder.chmod(0o700)
        assert _answers(scope, homes[1]) == (None, None, None, None)


# RR-02: the gateway's legacy loader is `json.load(f) or {}` under `except Exception` on every target
# (v2026.8.3:gateway/config.py:1262-1274; v1.0.2:gateway/config_loader.py:27-39), and config.yaml
# overlays it. A readable document it cannot parse is an empty legacy layer, not an unknown one.
@pytest.mark.parametrize('target', ['0.20.1', '0.21.5', '1.0.2'])
@pytest.mark.parametrize(('legacy', 'served'), [
    (b'{', True), (b'null', True), (b'[]', True), (b'0', True), (b'\xff{', True),
    (codecs.BOM_UTF8 + b'{"multiplex_profiles": false}', True),
    (b'{"multiplex_profiles": false}', True),
    (b'[1]', False),  # a truthy non-object document: the loader passes it on; not reproduced
    (None, False),  # a directory under the name: not readable as the file
])
def test_legacy_gateway_json_parse_fallback(tmp_path, check, target, legacy, served):
    _mirror(tmp_path, {'route': ROUTE})
    _sql(tmp_path / 'profiles/worker', ROUTING + ROW)
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: true\n')
    if legacy is None:
        (tmp_path / 'gateway.json').mkdir()
    else:
        _file(tmp_path, 'gateway.json', legacy)
    _expect_gateway(check, target, None, 0 if served else None)


@pytest.mark.skipif(os.name == 'nt', reason='stored POSIX modes')  # chmod(0) leaves it readable there
@pytest.mark.parametrize('target', ['0.20.1', '1.0.2'])
def test_unreadable_legacy_gateway_json_stays_unknown(tmp_path, target):
    _mirror(tmp_path, {'route': ROUTE})
    _sql(tmp_path / 'profiles/worker', ROUTING + ROW)
    _file(tmp_path, 'config.yaml', b'multiplex_profiles: true\n')
    _file(tmp_path, 'gateway.json', b'{')
    (tmp_path / 'gateway.json').chmod(0)
    try:
        with readonly_views(discover(tmp_path)) as homes:
            if homes[0].info('gateway.json').mode is None:
                pytest.skip('requires POSIX modes')
            assert gateway_launch_home(homes[-1], target, homes=homes) is None
            assert gateway_launch_home(homes[0], target, homes=homes) is homes[0]
    finally:
        (tmp_path / 'gateway.json').chmod(0o600)
