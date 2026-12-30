"""A variable that comes from an external secret source stays out of ``execute_code`` scripts.

The scrub drops names that look like credentials and admits the rest by prefix, so a vault entry with
an ordinary name (``USER_PIN``, ``LC_VAULT_VALUE``) reached every script. ``terminal.env_passthrough``
is the opt-in.
"""

import logging
import os
from pathlib import Path

import pytest

from agent.secret_sources import registry
from agent.secret_sources.base import ErrorKind, FetchResult, SecretSource
from hermes_cli import env_loader
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.tools._child_env_fixtures import child_env, run_code
from tools.code_execution_env import _scrub_child_env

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

    def fetch(self, cfg, home_path):
        if self.down:
            return FetchResult(error="unreachable", error_kind=ErrorKind.NETWORK)
        return FetchResult(secrets={**dict.fromkeys([*VAULT, "GOPROBE_SEAT"], VALUE), "LANG": "C.UTF-8"})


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
