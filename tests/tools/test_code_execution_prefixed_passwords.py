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
}
KEPT = {
    "USER": "alice", "HOME_COMPASS_DIR": "/srv/compass", "TERMINAL_PASSTHROUGH": "on", "USER_PASSENGER_HOST": "h",
    "USERS_DB_URL_RO": "postgres://db.example/app", "USER_CACHE_URL": "redis://cache:6379/0",
    "HOME_DB_PEER": "postgres://app@db:5432/app", "USER_DB_QUERY": "postgres://db:5432?application_name=a@b",
    "HOME_DOCS": "https://docs.example/?example=postgres://u:p@db/app", "CONDA_CHANNEL_ALIAS": "https://u:login@conda.example/ch",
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
