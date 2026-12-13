"""ADR-003 F1 — stdio child env: a per-server allowlist, not operator-wide forwarding.

The base scrub (``_SAFE_ENV_KEYS``) already existed. What changes: the external secret source is no
longer copied wholesale into every stdio child (that was an operator-wide allowlist), and a new
per-server ``env_passthrough: [NAME, ...]`` opts individual names in. Precedence is
base < env_passthrough < env, and a name shaped like a credential logs one INFO line when forwarded.
"""

import logging
from unittest.mock import patch

import pytest

from tools import mcp_tool_config as config

PARENT = {"PATH": "/usr/bin:/bin", "HOME": "/home/tester", "USER": "tester", "LANG": "C.UTF-8",
          "SHELL": "/bin/bash", "TERM": "xterm", "SECRET_SOURCE_ONLY": "value", "OPENAI_API_KEY": "sk-real"}


@pytest.fixture(autouse=True)
def _clean_log_dedupe(monkeypatch):
    monkeypatch.setattr(config, "_passthrough_logged", set())


def test_base_keys_present_and_unrelated_secrets_absent():
    with patch.dict("os.environ", PARENT, clear=True):
        result = config._build_safe_env(None)
    assert result["PATH"] == "/usr/bin:/bin" and result["HOME"] == "/home/tester"
    assert "OPENAI_API_KEY" not in result  # an unrelated secret never reaches a child
    assert "SECRET_SOURCE_ONLY" not in result


def test_secret_source_names_are_not_forwarded_wholesale():
    """The old door: every name the external secret source advertises was copied in."""
    with patch.dict("os.environ", PARENT, clear=True), \
         patch("hermes_cli.env_loader.secret_source_names", return_value=["SECRET_SOURCE_ONLY"]):
        result = config._build_safe_env(None)
    assert "SECRET_SOURCE_ONLY" not in result


def test_env_passthrough_name_reaches_the_child():
    with patch.dict("os.environ", PARENT, clear=True):
        result = config._build_safe_env(None, ["SECRET_SOURCE_ONLY"])
    assert result["SECRET_SOURCE_ONLY"] == "value"


def test_unset_passthrough_name_is_absent():
    with patch.dict("os.environ", PARENT, clear=True):
        result = config._build_safe_env(None, ["NOT_SET_ANYWHERE"])
    assert "NOT_SET_ANYWHERE" not in result


def test_precedence_base_below_passthrough_below_env():
    with patch.dict("os.environ", PARENT, clear=True):
        result = config._build_safe_env({"PATH": "/explicit/bin", "EXTRA": "from-env"}, ["PATH"])
        assert result["PATH"] == "/explicit/bin"  # env wins over passthrough and base
        assert result["EXTRA"] == "from-env"
    with patch.dict("os.environ", {**PARENT, "PATH": "/parent/bin"}, clear=True):
        assert config._build_safe_env(None, ["PATH"])["PATH"] == "/parent/bin"  # passthrough over base


def test_credential_shaped_passthrough_logs_once(caplog):
    with patch.dict("os.environ", PARENT, clear=True), caplog.at_level(logging.INFO, logger="tools.mcp_tool"):
        config._build_safe_env(None, ["OPENAI_API_KEY"])
        config._build_safe_env(None, ["OPENAI_API_KEY"])
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert len([m for m in infos if "OPENAI_API_KEY" in m and "env_passthrough" in m]) == 1


def test_non_credential_passthrough_does_not_log(caplog):
    with patch.dict("os.environ", PARENT, clear=True), caplog.at_level(logging.INFO, logger="tools.mcp_tool"):
        config._build_safe_env(None, ["GOOGLE_CLOUD_PROJECT"])
    assert not [r for r in caplog.records if "env_passthrough" in r.getMessage()]


def test_malformed_passthrough_entries_are_ignored():
    with patch.dict("os.environ", PARENT, clear=True):
        result = config._build_safe_env(None, [None, 42, "", "SECRET_SOURCE_ONLY"])
    assert result["SECRET_SOURCE_ONLY"] == "value"
    assert None not in result and 42 not in result


# ------------------------------------------- the audit's stdio servers keep their credentials

ATHENA_ANALYTICS = {
    "command": "uvx",
    "args": ["--from", "analytics-mcp==0.8.0", "analytics-mcp"],
    "env": {"GOOGLE_APPLICATION_CREDENTIALS": "/run/secrets/analytics.json", "GOOGLE_CLOUD_PROJECT": "my-project"},
}
ATHENA_GOOGLE_ADS = {
    "command": "uvx",
    "args": ["--from", "google-ads-mcp==0.0.5", "google-ads-mcp"],
    "env": {"GOOGLE_APPLICATION_CREDENTIALS": "/run/secrets/ads.json", "GOOGLE_PROJECT_ID": "ads-project"},
}


@pytest.mark.parametrize("entry, expected", [
    (ATHENA_ANALYTICS, {"GOOGLE_APPLICATION_CREDENTIALS": "/run/secrets/analytics.json",
                        "GOOGLE_CLOUD_PROJECT": "my-project"}),
    (ATHENA_GOOGLE_ADS, {"GOOGLE_APPLICATION_CREDENTIALS": "/run/secrets/ads.json",
                         "GOOGLE_PROJECT_ID": "ads-project"}),
], ids=["analytics", "google-ads"])
def test_athena_stdio_servers_still_get_their_explicit_env(entry, expected):
    """The audit says both servers declare their credentials in ``env``: no passthrough needed and
    the literal values must still reach the child, with no extra name forwarded."""
    from tools.mcp_tool_transport import _stdio_launch
    with patch.object(config, "_managed_launcher", return_value=None), \
         patch.dict("os.environ", {**PARENT, "SECRET_SOURCE_ONLY": "v"}, clear=True):
        _command, env, _cwd = _stdio_launch(entry)
    for name, value in expected.items():
        assert env[name] == value
    assert "SECRET_SOURCE_ONLY" not in env
    assert "OPENAI_API_KEY" not in env


def test_lsp_entry_spawns_with_exactly_the_base_set():
    """Regression from the test plan: the local ``lsp`` bridge needs PATH/HOME only."""
    from tools.mcp_tool_transport import _stdio_launch
    with patch.object(config, "_managed_launcher", return_value=None), \
         patch.dict("os.environ", PARENT, clear=True):
        _command, env, _cwd = _stdio_launch({"command": "node", "args": ["bridge.js"]})
    assert set(env) == {"PATH", "HOME", "USER", "LANG", "SHELL", "TERM"}
