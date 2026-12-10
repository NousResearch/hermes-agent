"""``/reload`` (``reload_env``) keeps config.yaml's ``terminal.*`` settings in force.

``terminal.*`` reaches the terminal tool through env vars bridged from config.yaml once per process.
``reload_env`` drops known keys missing from ``.env`` (``TERMINAL_ENV``, ``TERMINAL_SSH_KEY``,
``TERMINAL_SSH_PORT`` among them), so it must re-assert the config bridge afterwards, exactly as the
startup dotenv load does, or the backend silently falls back to ``local``.
"""

import os
import sys
import types

import pytest

from hermes_cli import env_loader
from hermes_cli.config import get_env_path, reload_env
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tools import terminal_tool

_SSH_CONFIG = (
    "terminal:\n  backend: ssh\n  ssh_host: sentinel-host\n  ssh_user: sentinel-user\n"
    "  ssh_port: 2222\n  ssh_key: /tmp/sentinel-key\n"
)


@pytest.fixture(autouse=True)
def _fresh_terminal_env(monkeypatch):
    monkeypatch.setattr(env_loader, "_LAUNCH_ENVIRON", None, raising=False)
    monkeypatch.setattr(env_loader, "_LOADED_DOTENV_KEYS", set())
    monkeypatch.setattr(terminal_tool, "_terminal_config_bridge_attempted", False)
    for name in [n for n in os.environ if n.startswith("TERMINAL_")]:
        monkeypatch.delenv(name)


def test_config_only_ssh_backend_survives_reload_env():
    env_path = get_env_path()
    (env_path.parent / "config.yaml").write_text(_SSH_CONFIG, encoding="utf-8")
    env_path.write_text("SENTINEL_UNRELATED=1\n", encoding="utf-8")
    assert terminal_tool._get_env_config()["env_type"] == "ssh"  # first lookup bridges config.yaml

    reload_env()

    config = terminal_tool._get_env_config()
    assert config["env_type"] == "ssh"
    assert (config["ssh_host"], config["ssh_port"], config["ssh_key"]) == ("sentinel-host", 2222, "/tmp/sentinel-key")
    assert reload_env() == 0  # dropping and re-asserting a bridged key is no change to report


def test_reload_env_keeps_config_backend_over_a_stale_dotenv_value():
    env_path = get_env_path()
    (env_path.parent / "config.yaml").write_text(_SSH_CONFIG, encoding="utf-8")
    env_path.write_text("", encoding="utf-8")
    assert terminal_tool._get_env_config()["env_type"] == "ssh"

    env_path.write_text("TERMINAL_ENV=local\n", encoding="utf-8")  # e.g. left by an older `hermes setup`
    reload_env()

    assert terminal_tool._get_env_config()["env_type"] == "ssh"


@pytest.mark.parametrize(("gateway_run", "expected"), [
    (None, "/home/me/project"),  # a CLI before its first chat turn
    (types.SimpleNamespace(_gateway_runner_ref=lambda: None), "/home/me/project"),  # chat() imported gateway.run
    (types.SimpleNamespace(_gateway_runner_ref=object), "/srv/workdir"),  # a gateway runner lives here
], ids=["cli", "cli-after-a-turn", "gateway"])
def test_reload_env_leaves_terminal_cwd_to_its_owner(monkeypatch, gateway_run, expected):
    """Without a gateway runner in the process, TERMINAL_CWD is the folder the CLI selected (its launch dir for a
    local backend, ``-w``, ``/resume``): ``/reload`` must not move it, or the next ``/new`` session, to
    ``terminal.cwd``, even after a chat turn imported ``gateway.run``. With a runner the config bridge owns it."""
    if gateway_run is None:
        monkeypatch.delitem(sys.modules, "gateway.run", raising=False)
    else:
        monkeypatch.setitem(sys.modules, "gateway.run", gateway_run)
    env_path = get_env_path()
    (env_path.parent / "config.yaml").write_text("terminal:\n  backend: local\n  cwd: /srv/workdir\n", encoding="utf-8")
    env_path.write_text("", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_CWD", "/home/me/project")

    reload_env()

    assert os.environ["TERMINAL_CWD"] == expected


def test_reload_env_still_applies_a_terminal_cwd_line_in_dotenv(monkeypatch):
    env_path = get_env_path()
    (env_path.parent / "config.yaml").write_text("terminal:\n  backend: local\n", encoding="utf-8")
    env_path.write_text("TERMINAL_CWD=/srv/from-dotenv\n", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_CWD", "/home/me/project")

    reload_env()

    assert os.environ["TERMINAL_CWD"] == "/srv/from-dotenv"


def test_reload_env_under_a_routed_home_does_not_bridge_that_profile_into_process_env(tmp_path):
    routed = tmp_path / "routed"
    routed.mkdir()
    (routed / "config.yaml").write_text("terminal:\n  backend: docker\n", encoding="utf-8")
    (routed / ".env").write_text("", encoding="utf-8")

    token = set_hermes_home_override(str(routed))
    try:
        reload_env()
    finally:
        reset_hermes_home_override(token)

    assert os.environ.get("TERMINAL_ENV") != "docker"


def test_terminal_lookup_while_reload_reads_config_yaml_still_sees_the_configured_backend(monkeypatch):
    """The bridge's config.yaml read can wait on the config lock; a terminal lookup in that window
    (the gateway reloads off-thread) must not resolve a backend the reload has dropped or not settled yet."""
    from hermes_cli import config as config_mod

    env_path = get_env_path()
    (env_path.parent / "config.yaml").write_text(_SSH_CONFIG, encoding="utf-8")
    env_path.write_text("TERMINAL_ENV=local\n", encoding="utf-8")  # stale value config.yaml overrides
    assert terminal_tool._get_env_config()["env_type"] == "ssh"
    real_bridge, seen = config_mod.apply_terminal_config_to_env, []

    def bridge_with_concurrent_lookup(**kwargs):
        seen.append(terminal_tool._get_env_config()["env_type"])
        return real_bridge(**kwargs)

    monkeypatch.setattr(config_mod, "apply_terminal_config_to_env", bridge_with_concurrent_lookup)
    reload_env()

    assert seen == ["ssh"]
    assert terminal_tool._get_env_config()["env_type"] == "ssh"


def test_reload_env_counts_a_terminal_setting_changed_only_in_config_yaml():
    env_path = get_env_path()
    config_path = env_path.parent / "config.yaml"
    config_path.write_text(_SSH_CONFIG + "  timeout: 60\n", encoding="utf-8")
    env_path.write_text("", encoding="utf-8")
    assert terminal_tool._get_env_config()["timeout"] == 60
    assert reload_env() == 0

    config_path.write_text(_SSH_CONFIG + "  timeout: 120\n", encoding="utf-8")

    assert reload_env() == 1
    assert terminal_tool._get_env_config()["timeout"] == 120


def test_one_reload_applies_a_dotenv_value_config_yaml_terminal_settings_reference(monkeypatch):
    env_path = get_env_path()
    (env_path.parent / "config.yaml").write_text(
        'terminal:\n  backend: ssh\n  ssh_host: "${SENTINEL_REF_HOST}"\n', encoding="utf-8")
    env_path.write_text("SENTINEL_REF_HOST=old.invalid\n", encoding="utf-8")
    monkeypatch.setenv("SENTINEL_REF_HOST", "old.invalid")  # as loaded from .env at startup
    assert terminal_tool._get_env_config()["ssh_host"] == "old.invalid"

    env_path.write_text("SENTINEL_REF_HOST=new.invalid\n", encoding="utf-8")

    assert reload_env() == 2  # the .env value and the terminal setting it feeds
    assert terminal_tool._get_env_config()["ssh_host"] == "new.invalid"
    assert reload_env() == 0


@pytest.mark.platforms("windows")
def test_reload_env_matches_mixed_case_dotenv_and_terminal_ref_on_windows(monkeypatch):
    env_path = get_env_path()
    (env_path.parent / "config.yaml").write_text(
        'terminal:\n  backend: ssh\n  ssh_host: "${sentinel_Ref_host}"\n', encoding="utf-8")
    monkeypatch.setenv("SENTINEL_REF_HOST", "old.invalid")
    assert terminal_tool._get_env_config()["ssh_host"] == "old.invalid"

    env_path.write_text("Sentinel_Ref_Host=new.invalid\n", encoding="utf-8")
    assert reload_env() == 2
    assert os.environ["SENTINEL_REF_HOST"] == "new.invalid"
    assert terminal_tool._get_env_config()["ssh_host"] == "new.invalid"
    assert reload_env() == 0


@pytest.mark.platforms("posix")
def test_reload_env_keeps_differently_cased_names_separate_on_posix(monkeypatch):
    env_path = get_env_path()
    (env_path.parent / "config.yaml").write_text(
        'terminal:\n  backend: ssh\n  ssh_host: "${SENTINEL_REF_HOST}"\n', encoding="utf-8")
    monkeypatch.setenv("SENTINEL_REF_HOST", "upper.invalid")
    monkeypatch.delenv("sentinel_ref_host", raising=False)
    assert terminal_tool._get_env_config()["ssh_host"] == "upper.invalid"

    env_path.write_text("sentinel_ref_host=lower.invalid\n", encoding="utf-8")
    assert reload_env() == 1
    assert os.environ["sentinel_ref_host"] == "lower.invalid"
    assert terminal_tool._get_env_config()["ssh_host"] == "upper.invalid"
