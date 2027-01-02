"""A variable that comes from an external secret source stays out of ``execute_code`` scripts.

The scrub drops names that look like credentials and admits the rest by prefix, so a vault entry with
an ordinary name (``USER_PIN``, ``LC_VAULT_VALUE``) reached every script. ``terminal.env_passthrough``
is the opt-in.
"""

import logging
import os
import sys
from pathlib import Path

import pytest

from agent import secret_scope
from agent.secret_sources import registry
from agent.secret_sources.base import ErrorKind, FetchResult, SecretSource
from agent.session_client_env import client_env_scope
from hermes_cli import env_loader
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.tools._child_env_fixtures import child_env, run_code
from tools.code_execution_env import _build_child_env, _probe_python, _scrub_child_env

VALUE = "tok-TEST-vault-value"
PLAIN = "plain-value"
VAULT = ["HOME_ASSISTANT_URL", "LC_VAULT_VALUE", "USER_PIN"]
NAMES = [*VAULT, "USER_PLAIN_VAR"]
READ_NAMES = f"import json, os; print(json.dumps({{k: os.environ.get(k) for k in {NAMES!r}}}))"


class _Vault(SecretSource):
    name = "probe_vault"
    label = "Probe vault"
    shape = "bulk"
    down = False
    dropped = False  # answers, but without any of the names (1Password reports unreadable entries as warnings)
    extra: dict[str, str] = {}

    def fetch(self, cfg, home_path):
        if self.down:
            return FetchResult(error="unreachable", error_kind=ErrorKind.NETWORK)
        if self.dropped:
            return FetchResult(warnings=["unreadable"])
        return FetchResult(secrets={**dict.fromkeys([*VAULT, "GOPROBE_SEAT"], VALUE), "LANG": "C.UTF-8", **self.extra})


@pytest.fixture
def vault_home(child_env, monkeypatch):  # health: allow F811 -- pytest fixture name doubles as the test parameter, the shape every file in tests/tools uses
    """A home whose configured source has filled the process environment, as at startup."""
    monkeypatch.setenv("USER_PLAIN_VAR", PLAIN)
    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("secrets: {probe_vault: {enabled: true}}\n", encoding="utf-8")
    registry._reset_registry_for_tests()
    source = _Vault()
    assert registry.register_source(source)
    env_loader._apply_external_secret_sources(home)
    assert os.environ["USER_PIN"] == VALUE
    yield home, source
    registry._reset_registry_for_tests()
    env_loader.reset_secret_source_cache()


def test_script_does_not_see_vault_values(vault_home, caplog):
    with caplog.at_level(logging.INFO, logger="tools.code_execution_tool"):
        assert run_code(READ_NAMES, mode="strict") == {**dict.fromkeys(VAULT), "USER_PLAIN_VAR": PLAIN}
    # The log names what is missing and where to allow it, never the value.
    assert all(text in caplog.text for text in [*VAULT, "terminal.env_passthrough"])
    assert VALUE not in caplog.text


def test_env_passthrough_opts_one_back_in(vault_home):
    home, _source = vault_home
    with (home / "config.yaml").open("a", encoding="utf-8") as config:
        config.write("terminal: {env_passthrough: [HOME_ASSISTANT_URL]}\n")
    assert run_code(READ_NAMES, mode="strict") == {
        **dict.fromkeys(VAULT), "HOME_ASSISTANT_URL": VALUE, "USER_PLAIN_VAR": PLAIN}


def test_values_left_by_a_failed_refresh_stay_out(vault_home):
    """The refresh empties the profile's snapshot; the earlier values are still in the environment."""
    home, source = vault_home
    source.down = True
    env_loader.reset_secret_source_cache(home)
    env_loader._apply_external_secret_sources(home)
    assert os.environ["USER_PIN"] == VALUE and not env_loader.get_secret_source_values(home)
    child = _scrub_child_env(dict(os.environ))
    assert not set(VAULT) & set(child) and child["USER_PLAIN_VAR"] == PLAIN


def test_process_wide_names_still_reach_the_script(vault_home):
    """A helper that prints a whole environment supplies ``LANG`` or ``PATH`` too."""
    home, _source = vault_home
    assert "LANG" in env_loader.get_secret_source_values(home)
    assert _scrub_child_env(dict(os.environ))["LANG"] == "C.UTF-8"


def test_client_toolchain_name_is_not_an_opt_in(vault_home):
    env = {**os.environ, "GOPROBE_ROOT": PLAIN}
    child = _scrub_child_env(env, toolchain=frozenset({"GOPROBE_SEAT", "GOPROBE_ROOT"}))
    assert "GOPROBE_SEAT" in env and "GOPROBE_SEAT" not in child and child["GOPROBE_ROOT"] == PLAIN


def test_another_profiles_vault_does_not_hide_an_ordinary_name(vault_home):
    home, _source = vault_home
    second = home / "profiles" / "second"
    second.mkdir(parents=True)
    token = set_hermes_home_override(str(second))
    try:
        assert _scrub_child_env({"LC_VAULT_VALUE": PLAIN}) == {"LC_VAULT_VALUE": PLAIN}
    finally:
        reset_hermes_home_override(token)


def _refresh(home):
    env_loader.reset_secret_source_cache(home)
    env_loader._apply_external_secret_sources(home)


def test_a_name_the_shell_already_set_gets_one_answer_before_and_after_an_outage(vault_home, monkeypatch):
    """The source skips a name that is already set, so Hermes never wrote it; the vault still names it."""
    home, source = vault_home
    monkeypatch.setenv("USER_PRESET", PLAIN)
    source.extra = {"USER_PRESET": VALUE}
    for source.down, source.dropped in ((False, False), (True, False), (True, False), (False, True)):
        _refresh(home)
        assert os.environ["USER_PRESET"] == PLAIN
        assert not {"USER_PRESET", *VAULT} & set(_scrub_child_env(dict(os.environ)))


def test_a_script_started_while_a_pull_publishes_does_not_get_the_new_value(vault_home, monkeypatch):
    home, source = vault_home
    source.extra = {"USER_LATE": VALUE}
    publish, seen = env_loader._publish_staged_env, []

    def _publish(*args):
        publish(*args)
        assert os.environ["USER_LATE"] == VALUE
        seen.append(_scrub_child_env(dict(os.environ)))

    monkeypatch.setattr(env_loader, "_publish_staged_env", _publish)
    _refresh(home)
    assert len(seen) == 1 and "USER_LATE" not in seen[0]


def test_a_served_profiles_own_env_value_is_withheld_like_the_launch_profiles(vault_home, monkeypatch):
    home, source = vault_home
    second = home / "profiles" / "second"
    second.mkdir(parents=True)
    (second / "config.yaml").write_text("secrets: {probe_vault: {enabled: true}}\n", encoding="utf-8")
    (second / ".env").write_text(f"USER_PIN={PLAIN}\nUSER_OWN={PLAIN}\n", encoding="utf-8")
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", True)
    home_token = set_hermes_home_override(str(second))
    try:
        for source.down, source.dropped in ((False, False), (True, False), (False, True)):
            env_loader.reset_secret_source_cache(second)
            env_loader.hydrate_profile_secret_sources(second)
            scope = secret_scope.set_secret_scope(secret_scope.build_profile_secret_scope(second))
            try:
                child = _build_child_env(rpc_endpoint="", rpc_token="", tmpdir=str(home), child_python="python-probe")
            finally:
                secret_scope.reset_secret_scope(scope)
            assert not set(VAULT) & set(child) and child["USER_OWN"] == PLAIN
        # The profile's credential scope is untouched by the record: only applied values are in the snapshot.
        assert "USER_PIN" not in env_loader.get_secret_source_values(second)
    finally:
        reset_hermes_home_override(home_token)


def test_session_and_toolchain_settings_a_helper_echoes_still_reach_the_script(vault_home, monkeypatch):
    """A helper that ends in ``env`` supplies back what Hermes was started with."""
    home, source = vault_home
    session = {"TERM": "xterm", "LOGNAME": "env-test", "LC_CTYPE": "C.UTF-8", "XDG_RUNTIME_DIR": "/run/probe",
               "CONDA_PREFIX": "/opt/conda"}
    for name, value in session.items():
        monkeypatch.setenv(name, value)
    source.extra = {**session, "GOPATH": "/vault/go", "HERMES_CRON_SCRIPT": "1"}
    client = {"GOPATH": "/client/go", "CONDA_PREFIX": "/client/conda", "HERMES_CRON_SCRIPT": "1"}
    for source.down in (False, True):
        _refresh(home)
        child = _scrub_child_env(dict(os.environ))
        assert {name: child.get(name) for name in session} == session and not set(VAULT) & set(child)
        with client_env_scope(client):
            child = _build_child_env(rpc_endpoint="", rpc_token="", tmpdir=str(home), child_python="python-probe")
            assert {name: child.get(name) for name in client} == client
            seen = _probe_python(sys.executable, "import os; print(os.environ.get('CONDA_PREFIX'))", text=True)
        assert seen.stdout.strip() == "/client/conda"


def test_windows_system_names_are_kept_only_there(vault_home):
    _home, source = vault_home
    source.extra = {"SYSTEMROOT": "C:\\Windows", "USERNAME": VALUE}
    _refresh(_home)
    env = {"SYSTEMROOT": "C:\\Windows", "USERNAME": "someone"}
    assert _scrub_child_env(env, is_windows=True) == env
    assert _scrub_child_env(env, is_windows=False) == {}


def test_log_does_not_claim_where_the_value_came_from(vault_home, caplog):
    with caplog.at_level(logging.INFO, logger="tools.code_execution_tool"):
        assert _scrub_child_env({"USER_PIN": PLAIN}) == {}
    assert "whose name a secret source also supplies: USER_PIN" in caplog.text and "come from" not in caplog.text
