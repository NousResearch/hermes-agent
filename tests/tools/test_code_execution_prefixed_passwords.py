"""A password in a variable whose name starts like a system one stays out of ``execute_code`` scripts.

The scrub admits names by prefix (``USER``, ``HOME``, ``TERM``...), which also matches an operator's
own ``USER_PASS`` or ``HOME_DB_URL``. ``terminal.env_passthrough`` remains the opt-in."""

import sys

import pytest

from agent.session_client_env import client_env_rules, client_env_scope, collect_client_env
from tests.tools._child_env_fixtures import child_env  # the fixture, taken by name below
from tests.tools._child_env_fixtures import run_code
from tools.code_execution_env import _build_child_env, _scrub_child_env

WITHHELD = {
    "USER_PASS": "hunter2TEST", "HOME_x_Pass": "hunter2TEST", "HOMELAB_PASS": "hunter2TEST",
    "USERS_DB_URL": "postgres://app:hunter2TEST@db/app", "HOME_DB": "postgresql+psycopg://app:p%40TEST@db/app",
    "USER_CACHE": "redis://:hunter2TEST@cache:6379/0", "USER_MONGO": "mongodb+srv://u:hunter2TEST@c.example/d",
    "TERM_QUEUE": "AMQPS://u:hunter2TEST@mq/vhost", "USER_ODD": "mysql://u:p@TEST:x@db/app",
    "HOME_DB_FIELD": "postgresql://db/app?user=app&password=hunter2TEST", "USER_DB_SQLSERVER": "jdbc:sqlserver://db:1433;user=sa;Password=hunter2TEST",
    "HOME_DB_SLASH": "postgresql://app:hunter2/TEST@db/app", "HOME_DB_MARKS": "postgresql://app:hunter2?TE#ST@db/app",
    "USER_DB_AZURE": "postgresql://admin@myserver:hunter2TEST@myserver.example/db", "USER_DB_QUOTED": "'mysql://u:hunter2TEST@db/app'",
    "USER_DB_MSSQL": "mssql+pyodbc://u:hunter2TEST@db/app", "USER_DB_COCKROACH": "cockroachdb://u:hunter2TEST@db/app",
    "USER_DB_CLICKHOUSE": "clickhouse://u:hunter2TEST@db/app", "USER_DB_ORACLE": "oracle://u:hunter2TEST@db/app", "USER_DB_JDBC": "jdbc:mysql://u:hunter2TEST@db/app",
    "HOME_DB_SLASH_FIRST": "postgresql://app:/hunter2TEST@db/app", "USER_DB_RAILS": "mysql2://u:hunter2TEST@db/app",
    "USER_DB_GIS": "postgis://u:hunter2TEST@db/app", "USER_DB_STORE": "mongodb://db/app?tls=true&tlsCertificateFilePassword=hunter2TEST",
    "USER_DB_PORTLIKE": "postgres://u:123;mode=x@db/app",
    "HOME_DB_SPACED": "jdbc:sqlserver://db:1433;databaseName=Sales DB;user=sa; password=hunter2TEST",
    "HOME_DB_SPACED_LOGIN": "postgres://u:my hunter2TEST@db/app",
    "HOME_DB_REPLICATION": "jdbc:mysql:replication://u:hunter2TEST@h1,h2/db",
    "HOME_DB_BALANCED": "jdbc:mariadb:loadbalance://h/db?password=hunter2TEST",
    "HOME_DB_SRV": "jdbc:mysql+srv:loadbalance://u:hunter2TEST@h/db",
    "HOME_DB_R2DBC": "r2dbc:postgresql://u:hunter2TEST@db/app",
    "HOME_DB_POOL": "r2dbc:pool:postgresql://u:hunter2TEST@db/app",
    "USER_DB_SQLSERVER_LOGIN": "sqlserver://u:hunter2TEST@db/app",
    "HOME_DB_SPACED_EQUALS": "jdbc:sqlserver://db:1433;user = sa;password = hunter2TEST",
    "HOME_DB_VERSIONED": "jdbc:tc:postgresql:9.6.8:///app?user=t&password=hunter2TEST",
    "HOME_DB_NUMBERED": "jdbc:mysql://db/app?user=a&password1=hunter2TEST",
}
KEPT = {
    "USER": "alice", "HOME_COMPASS_DIR": "/srv/compass", "TERMINAL_PASSTHROUGH": "on", "USER_PASSENGER_HOST": "h",
    "USERS_DB_URL_RO": "postgres://db.example/app", "USER_CACHE_URL": "redis://cache:6379/0",
    "HOME_DB_PEER": "postgres://app@db:5432/app", "USER_DB_QUERY": "postgres://db:5432?application_name=a@b",
    "HOME_DOCS": "https://docs.example/?example=postgres://u:p@db/app", "CONDA_CHANNEL_ALIAS": "https://u:login@conda.example/ch",
    "HOME_DB_IPV6": "postgres://app@[::1]:5432/app?application_name=a@b", "HOME_DB_HOSTS": "postgres://h1:5432,[::1]:5433/app?application_name=a@b",
    "HOME_DB_NO_PORT": "postgres://db/app?options=a:b@c&password=", "USER_DB_JDBC_URL": "jdbc:postgresql://db:5432/app?user=app",
    "HOME_DB_AZURE_LOGIN": "jdbc:sqlserver://db:1433;user=me@srv;authentication=ActiveDirectoryIntegrated",
    "HOME_DB_AZURE_SPACED": "jdbc:sqlserver://db:1433;Application Name=My App;user=me@srv",
    "HOME_DB_AZURE_NO_PORT": "jdbc:sqlserver://db;trustStore=C:/My Certs/x;user=me@srv",
    "USER_CACHE_LIST": "redis://cache:6379 redis://app@cache2:6379",
    "HOME_DB_REPLICATION_RO": "jdbc:mysql:replication://h1:3306,h2:3306/db?user=app@b",
    "USER_CACHE_QUOTED": "'redis://cache:6379' 'redis://app@cache2:6379'", "USER_CACHE_SEMICOLON": "redis://cache:6379; redis://app@cache2:6379",
    "HOME_DB_NUMBERED_EMPTY": "jdbc:mysql://db/app?user=a&password1=&password2=", "HOME_DB_POLICY": "jdbc:mysql://db/app?user=a&passwordPolicy1=strict",
}


@pytest.mark.platforms("linux", "macos")
def test_script_gets_no_prefixed_password(child_env, monkeypatch):  # health: allow F811 -- pytest fixture name doubles as the test parameter, the shape every file in tests/tools uses
    from terminal_backends.env_passthrough import register_env_passthrough
    values = {**WITHHELD, **KEPT}
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    register_env_passthrough(["HOMELAB_PASS", "USER_CACHE"])
    seen = run_code(f"import json, os; print(json.dumps({{k: os.environ.get(k) for k in {sorted(values)!r}}}))")
    passed = {*KEPT, "HOMELAB_PASS", "USER_CACHE"}
    # Output redaction may mask a value on its way back, so what is compared is whether it arrived.
    assert {name for name, value in seen.items() if value is not None} == passed


@pytest.mark.parametrize("name", sorted(WITHHELD))
def test_withheld_unless_the_operator_lists_it(name):
    env = {name: WITHHELD[name]}
    assert name not in _scrub_child_env(env, is_passthrough=lambda _: False)
    # A toolchain name the client's own config lists is an opt-in too.
    assert _scrub_child_env(env, is_passthrough=lambda _: False, toolchain=frozenset(env)) == env


@pytest.mark.parametrize("name", sorted(KEPT))
def test_ordinary_values_still_pass(name):
    env = {name: KEPT[name]}
    assert _scrub_child_env(env, is_passthrough=lambda _: False) == env


def test_a_clients_toolchain_prefix_carries_no_password(tmp_path):
    """A CLI session's client sends every ``CONDA_``/``NODE_`` name of its shell; only a name listed in
    ``terminal.client_env_passthrough`` may hold a password."""
    shell = {"CONDA_PASS": "hunter2TEST", "NODE_DB_URL": "postgres://u:hunter2TEST@db/app", "NODE_LISTED_PASS": "hunter2TEST",
             "NODE_OPTIONS": "--max-old-space-size=4096"}
    config = {"terminal": {"client_env_passthrough": ["NODE_LISTED_PASS"]}}
    with client_env_scope(collect_client_env(shell, config), rules=client_env_rules(config)):
        env = _build_child_env(rpc_endpoint="sock", rpc_token="t", tmpdir=str(tmp_path), child_python=sys.executable)
    assert set(shell) & set(env) == {"NODE_LISTED_PASS", "NODE_OPTIONS"}
