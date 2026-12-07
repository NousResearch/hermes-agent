"""Presence-sensitive config bridging for local scope limits."""
import os

from hermes_cli.config import apply_terminal_config_to_env, load_config, terminal_config_owned_env_vars
from hermes_cli.config_effective import load_user_config_effective
from hermes_cli.cli_config_load import _mirror_config_to_env
from gateway.run import _bridge_terminal_config_to_env


def test_merged_defaults_do_not_erase_existing_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "256")
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_SWAP_MAX_MB", "0")
    merged = load_config()
    assert merged["terminal"]["local_memory_max_mb"] == ""
    _mirror_config_to_env(merged, {}, False)
    _bridge_terminal_config_to_env({})
    assert os.environ["TERMINAL_LOCAL_MEMORY_MAX_MB"] == "256"
    assert os.environ["TERMINAL_LOCAL_MEMORY_SWAP_MAX_MB"] == "0"


def test_generated_empty_defaults_do_not_erase_worker_override(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "256")
    path = tmp_path / "config.yaml"
    path.write_text('terminal:\n  local_memory_max_mb: ""\n  local_memory_swap_max_mb: ""\n')
    user = load_user_config_effective(path)
    _mirror_config_to_env(load_config(), user, True)
    _bridge_terminal_config_to_env(user["terminal"])
    target = {"TERMINAL_LOCAL_MEMORY_MAX_MB": "256"}
    apply_terminal_config_to_env(env=target)
    assert target["TERMINAL_LOCAL_MEMORY_MAX_MB"] == "256"
    assert "TERMINAL_LOCAL_MEMORY_MAX_MB" not in terminal_config_owned_env_vars(user["terminal"])
    assert os.environ["TERMINAL_LOCAL_MEMORY_MAX_MB"] == "256"


def test_explicit_config_bridges_to_cli_and_gateway(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "999")
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_SWAP_MAX_MB", "999")
    config_path = tmp_path / "config.yaml"
    config_path.write_text("terminal:\n  local_memory_max_mb: 128\n  local_memory_swap_max_mb: 0\n")
    user = load_user_config_effective(config_path)
    merged = load_config()
    _mirror_config_to_env(merged, user, True)
    assert os.environ["TERMINAL_LOCAL_MEMORY_MAX_MB"] == "128"
    assert os.environ["TERMINAL_LOCAL_MEMORY_SWAP_MAX_MB"] == "0"
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_MAX_MB", "999")
    monkeypatch.setenv("TERMINAL_LOCAL_MEMORY_SWAP_MAX_MB", "999")
    _bridge_terminal_config_to_env(user["terminal"])
    assert os.environ["TERMINAL_LOCAL_MEMORY_MAX_MB"] == "128"
    assert os.environ["TERMINAL_LOCAL_MEMORY_SWAP_MAX_MB"] == "0"
