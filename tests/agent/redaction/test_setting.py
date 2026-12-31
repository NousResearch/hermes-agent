"""A ``HERMES_REDACT_SECRETS`` left blank does not turn redaction off."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from agent import redact
from agent.redaction.setting import redaction_flag_enabled
from agent.secret_scope import reset_secret_scope, set_secret_scope
from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(("raw", "enabled"), [
    (None, True), ("", True), ("  ", True), ("\t", True), (" true ", True), ("ON", True), (True, True), ("1", True),
    ("false", False), (" False ", False), ("0", False), ("off", False), (False, False), ("maybe", False),
])
def test_only_a_written_value_turns_redaction_off(raw, enabled):
    assert redaction_flag_enabled(raw) is enabled


@pytest.mark.parametrize(("dotenv", "config", "enabled"), [
    ("HERMES_REDACT_SECRETS=\n", "{}\n", True),
    ("HERMES_REDACT_SECRETS=' true '\n", "{}\n", True),
    ("HERMES_REDACT_SECRETS=false\n", "{}\n", False),
    # A blank line decides nothing, so the setting written in config.yaml still counts.
    ("HERMES_REDACT_SECRETS=\n", "security:\n  redact_secrets: false\n", False),
])
def test_a_started_process(tmp_path, dotenv, config, enabled):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / ".env").write_text(dotenv)
    (home / "config.yaml").write_text(config)
    env = {k: v for k, v in os.environ.items() if k != "HERMES_REDACT_SECRETS"} | {"HERMES_HOME": str(home)}
    out = subprocess.run([sys.executable, "-c", "import hermes_cli.main, agent.redact as r; print('on' if r._REDACT_ENABLED else 'off')"],
                         cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=60, check=True)
    assert out.stdout.split()[-1] == ("on" if enabled else "off")


@pytest.mark.parametrize("live_scope", [True, False])
@pytest.mark.parametrize(("config", "enabled"), [(None, True), ("false", False)])
def test_a_routed_profile(tmp_path, live_scope, config, enabled):
    home = set_hermes_home_override(str(tmp_path))
    scope = set_secret_scope({"HERMES_REDACT_SECRETS": ""} if live_scope else None)
    key = hermes_home_key()
    try:
        redact.note_env_policy(key, "")
        redact.note_config_policy(key, config)
        assert redact._redact_enabled() is enabled
    finally:
        redact._ENV_POLICY_BY_HOME.pop(key, None)
        redact._CONFIG_POLICY_BY_HOME.pop(key, None)
        reset_secret_scope(scope)
        reset_hermes_home_override(home)
