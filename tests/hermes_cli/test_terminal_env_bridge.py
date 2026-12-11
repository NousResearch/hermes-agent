"""Unit tests for the unified typed terminal config -> env surface (#151791 Step 2)."""

from __future__ import annotations

import logging
import os
import sys
import types
from pathlib import Path

from hermes_cli import config as hc_config
from hermes_cli import terminal_env as hc_terminal_env
from hermes_cli.config import apply_terminal_config_to_env
from hermes_cli.terminal_env import (
    TERMINAL_CONFIG_ENV_MAP,
    ResolvedTerminalEnv,
    apply_terminal_env,
    resolve_terminal_env,
)


def test_resolve_terminal_env_is_pure_and_tracks_provenance(monkeypatch):
    """Explicit raw config > base_env > default, with per-key source tracking and no os.environ mutation."""
    monkeypatch.setenv("TERMINAL_ENV", "ambient-must-not-be-read")
    before = dict(os.environ)

    res = resolve_terminal_env(
        raw_terminal={"timeout": 90, "modal_mode": "remote", "temp_dir": "/tmp/custom"},
        default_terminal={"backend": "local", "timeout": 180, "docker_image": "default/img:1"},
        base_env={"TERMINAL_ENV": "docker", "TERMINAL_TIMEOUT": "60"},
        should_override=True,
    )

    assert isinstance(res, ResolvedTerminalEnv)
    assert dict(os.environ) == before  # pure: zero os.environ side effects
    assert res.backend == "docker"
    assert res.values["TERMINAL_ENV"] == "docker"
    assert res.sources["TERMINAL_ENV"] == "env"
    assert res.values["TERMINAL_TIMEOUT"] == "90"
    assert res.sources["TERMINAL_TIMEOUT"] == "config"
    assert res.values["TERMINAL_MODAL_MODE"] == "remote"
    assert res.values["TERMINAL_TEMP_DIR"] == "/tmp/custom"
    assert res.values["TERMINAL_DOCKER_IMAGE"] == "default/img:1"
    assert res.sources["TERMINAL_DOCKER_IMAGE"] == "default"
    assert res.docker_image_pinned is False


def test_yaml_null_is_skipped_not_serialized_as_none_string():
    """YAML ``null`` must not write the literal string ``"None"`` into TERMINAL_*."""
    res = resolve_terminal_env(
        raw_terminal={"docker_image": None, "timeout": None},
        default_terminal={"docker_image": "default/img:1"},
        base_env={"TERMINAL_TIMEOUT": "120"},
        should_override=True,
    )
    assert res.values["TERMINAL_DOCKER_IMAGE"] == "default/img:1"
    assert res.sources["TERMINAL_DOCKER_IMAGE"] == "default"
    assert res.values["TERMINAL_TIMEOUT"] == "120"
    assert res.sources["TERMINAL_TIMEOUT"] == "env"
    assert res.docker_image_pinned is False


def test_falsy_explicit_values_override_env_and_defaults():
    """Explicit False, 0, [], {} in raw config must override env/default (presence, not truthiness)."""
    res = resolve_terminal_env(
        raw_terminal={
            "container_persistent": False,
            "persistent_shell": False,
            "timeout": 0,
            "docker_volumes": [],
            "docker_env": {},
        },
        default_terminal={"container_persistent": True, "timeout": 180},
        base_env={
            "TERMINAL_CONTAINER_PERSISTENT": "true",
            "TERMINAL_TIMEOUT": "60",
            "TERMINAL_DOCKER_VOLUMES": '["/a:/b"]',
        },
        should_override=True,
    )
    assert res.values["TERMINAL_CONTAINER_PERSISTENT"] == "False"
    assert res.sources["TERMINAL_CONTAINER_PERSISTENT"] == "config"
    assert res.values["TERMINAL_PERSISTENT_SHELL"] == "False"
    assert res.values["TERMINAL_TIMEOUT"] == "0"
    assert res.values["TERMINAL_DOCKER_VOLUMES"] == "[]"
    assert res.values["TERMINAL_DOCKER_ENV"] == "{}"


def test_apply_terminal_config_to_env_preserves_managed_pin_and_env_expansion(tmp_path, monkeypatch):
    """Default bridge path must honor managed-scope pins and ${VAR} expansion from load_config_readonly."""
    home = tmp_path / "home"
    managed = tmp_path / "managed"
    home.mkdir()
    managed.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("REPRO_PROJ_DIR", "/srv/expanded-proj")
    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
    monkeypatch.setattr(hc_config, "_LOAD_CONFIG_CACHE", {})
    monkeypatch.setattr(hc_config, "_RAW_CONFIG_CACHE", {})

    (home / "config.yaml").write_text(
        "terminal:\n  backend: local\n  cwd: ${REPRO_PROJ_DIR}\n", encoding="utf-8",
    )
    (managed / "config.yaml").write_text(
        "terminal:\n  backend: docker\n", encoding="utf-8",
    )

    env: dict[str, str] = {"TERMINAL_DOCKER_ENV": '{"KEEP": "1"}'}
    apply_terminal_config_to_env(env=env)
    assert env["TERMINAL_ENV"] == "docker"
    assert env["TERMINAL_CWD"] == "/srv/expanded-proj"
    assert env["TERMINAL_DOCKER_ENV"] == '{"KEEP": "1"}'


def test_apply_terminal_config_to_env_yaml_null_does_not_clear_env_docker_env(tmp_path, monkeypatch):
    """Regression for Greptile P1: ``terminal.docker_env: null`` must not overwrite TERMINAL_DOCKER_ENV with {}."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)
    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
    monkeypatch.setattr(hc_config, "_LOAD_CONFIG_CACHE", {})
    monkeypatch.setattr(hc_config, "_RAW_CONFIG_CACHE", {})

    (home / "config.yaml").write_text("terminal:\n  docker_env: null\n", encoding="utf-8")

    env: dict[str, str] = {"TERMINAL_DOCKER_ENV": '{"KEEP": "1"}'}
    apply_terminal_config_to_env(env=env)
    assert env["TERMINAL_DOCKER_ENV"] == '{"KEEP": "1"}'


def test_apply_terminal_config_to_env_managed_env_type_overrides_ambient_env(tmp_path, monkeypatch):
    """Managed legacy ``terminal.env_type`` must resolve to that backend, not DEFAULT_CONFIG's local."""
    from hermes_cli import config_effective

    home = tmp_path / "home"
    managed = tmp_path / "managed"
    home.mkdir()
    managed.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
    monkeypatch.setattr(hc_config, "_LOAD_CONFIG_CACHE", {})
    monkeypatch.setattr(hc_config, "_RAW_CONFIG_CACHE", {})
    monkeypatch.setattr(config_effective, "_EFFECTIVE_CACHE", {})

    (home / "config.yaml").write_text("terminal:\n  timeout: 5\n", encoding="utf-8")
    (managed / "config.yaml").write_text("terminal:\n  env_type: docker\n", encoding="utf-8")

    env: dict[str, str] = {"TERMINAL_ENV": "ssh"}
    apply_terminal_config_to_env(env=env)
    assert env["TERMINAL_ENV"] == "docker"
    assert env["TERMINAL_TIMEOUT"] == "5"


def test_classic_cli_managed_only_terminal_sudo_password_and_backend(tmp_path, monkeypatch):
    """Managed-only terminal keys still bridge sudo_password and override ambient TERMINAL_ENV in CLI."""
    from hermes_cli import config_effective
    from hermes_cli.cli_config_load import load_cli_config

    home = tmp_path / "home"
    managed = tmp_path / "managed"
    home.mkdir()
    managed.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.delitem(sys.modules, "gateway.run", raising=False)
    monkeypatch.setattr(hc_config, "_LOAD_CONFIG_CACHE", {})
    monkeypatch.setattr(hc_config, "_RAW_CONFIG_CACHE", {})
    monkeypatch.setattr(config_effective, "_EFFECTIVE_CACHE", {})

    (home / "config.yaml").write_text("model:\n  default: test-model\n", encoding="utf-8")
    (managed / "config.yaml").write_text(
        "terminal:\n  backend: docker\n  sudo_password: managed-secret\n", encoding="utf-8",
    )

    load_cli_config()
    assert os.environ["TERMINAL_ENV"] == "docker"
    assert os.environ["SUDO_PASSWORD"] == "managed-secret"


def test_classic_cli_partial_terminal_config_preserves_exported_terminal_env(monkeypatch):
    """Regression for #100949: a partial terminal: section must not synthesize local over TERMINAL_ENV."""
    from hermes_cli.cli_config_load import _mirror_config_to_env

    monkeypatch.delitem(sys.modules, "gateway.run", raising=False)
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.delenv("TERMINAL_TIMEOUT", raising=False)
    config = {"terminal": {"backend": "local", "timeout": 240, "cwd": "."}}
    user = {"terminal": {"timeout": 240}}

    _mirror_config_to_env(config, user, True)

    assert os.environ["TERMINAL_ENV"] == "docker"
    assert os.environ["TERMINAL_TIMEOUT"] == "240"
    assert config["terminal"]["backend"] == "docker"
    assert config["terminal"]["env_type"] == "docker"


def test_classic_cli_inside_gateway_never_sets_unset_terminal_cwd(monkeypatch):
    """When gateway.run is imported and TERMINAL_CWD is unset, _mirror_config_to_env must leave it unset."""
    from hermes_cli.cli_config_load import _mirror_config_to_env

    monkeypatch.setitem(sys.modules, "gateway.run", types.ModuleType("gateway.run"))
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    terminal = {"backend": "docker", "cwd": "/should/not/be/written"}
    _mirror_config_to_env({"terminal": dict(terminal)}, {"terminal": terminal}, True)
    assert "TERMINAL_CWD" not in os.environ


def test_gateway_bridge_preserves_env_for_unset_keys_and_never_bridges_sudo_password(monkeypatch):
    """Gateway bridge uses the unified resolver, preserves SSH ~, tracks pin, and never leaks sudo_password."""
    from gateway.run import _bridge_config_to_env

    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setenv("TERMINAL_DOCKER_IMAGE", "user/img:9")
    monkeypatch.delenv("TERMINAL_DOCKER_IMAGE_PINNED", raising=False)
    monkeypatch.delenv("TERMINAL_MODAL_MODE", raising=False)
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)

    _bridge_config_to_env(
        {"terminal": {"timeout": 300, "modal_mode": "remote", "cwd": "~/work", "sudo_password": "secret"}},
    )

    assert os.environ["TERMINAL_ENV"] == "ssh"
    assert os.environ["TERMINAL_TIMEOUT"] == "300"
    assert os.environ["TERMINAL_MODAL_MODE"] == "remote"
    assert os.environ["TERMINAL_CWD"] == "~/work"  # SSH remote tilde preserved
    assert os.environ["TERMINAL_DOCKER_IMAGE"] == "user/img:9"
    assert os.environ["TERMINAL_DOCKER_IMAGE_PINNED"] == "1"
    assert "SUDO_PASSWORD" not in os.environ  # never leaked onto gateway env


def test_legacy_env_type_alias_normalized_and_warns_once(monkeypatch, caplog):
    monkeypatch.setattr(hc_terminal_env, "_WARNED_LEGACY_TERMINAL_KEYS", set())
    with caplog.at_level(logging.WARNING, logger="hermes_cli.terminal_env"):
        env: dict[str, str] = {}
        apply_terminal_env(target=env, raw_terminal={"env_type": "docker"}, default_terminal={}, should_override=True)
        apply_terminal_env(target=env, raw_terminal={"env_type": "docker"}, default_terminal={}, should_override=True)

    assert env["TERMINAL_ENV"] == "docker"
    warnings = [r.message for r in caplog.records if "terminal.env_type" in r.message]
    assert len(warnings) == 1

    # Canonical `backend` wins when both `backend` and `env_type` are present.
    res = resolve_terminal_env(raw_terminal={"backend": "ssh", "env_type": "docker"})
    assert res.backend == "ssh"
    assert res.values["TERMINAL_ENV"] == "ssh"


def test_legacy_sudo_password_classic_cli_fallback_preserves_users_while_dotenv_wins(tmp_path, monkeypatch, caplog):
    """terminal.sudo_password is not in TERMINAL_CONFIG_ENV_MAP; classic CLI fallback preserves legacy users."""
    from hermes_cli.cli_config_load import _mirror_config_to_env

    assert "sudo_password" not in TERMINAL_CONFIG_ENV_MAP
    monkeypatch.delitem(sys.modules, "gateway.run", raising=False)
    monkeypatch.setattr(hc_terminal_env, "_WARNED_LEGACY_TERMINAL_KEYS", set())

    # 1. Legacy plaintext password works in classic CLI when SUDO_PASSWORD unset, with one-time warning
    # naming the active profile's displayed home (never hardcoded ~/.hermes).
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "profiles" / "work"))
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    with caplog.at_level(logging.WARNING, logger="hermes_cli.terminal_env"):
        _mirror_config_to_env(
            {"terminal": {"backend": "docker"}}, {"terminal": {"backend": "docker", "sudo_password": "legacy-pw"}}, True,
        )
        assert os.environ["SUDO_PASSWORD"] == "legacy-pw"
        monkeypatch.delenv("SUDO_PASSWORD", raising=False)
        _mirror_config_to_env(
            {"terminal": {"backend": "docker"}}, {"terminal": {"backend": "docker", "sudo_password": "legacy-pw"}}, True,
        )
        assert os.environ["SUDO_PASSWORD"] == "legacy-pw"
    warnings = [r.message for r in caplog.records if "terminal.sudo_password" in r.message]
    assert len(warnings) == 1
    assert "profiles/work/.env" in warnings[0]

    # 2. Explicit empty string "" suppresses interactive prompt without plaintext warning.
    monkeypatch.setattr(hc_terminal_env, "_WARNED_LEGACY_TERMINAL_KEYS", set())
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="hermes_cli.terminal_env"):
        _mirror_config_to_env(
            {"terminal": {"backend": "docker"}}, {"terminal": {"backend": "docker", "sudo_password": ""}}, True,
        )
    assert os.environ["SUDO_PASSWORD"] == ""
    assert not [r for r in caplog.records if "terminal.sudo_password" in r.message]

    # 3. .env / process SUDO_PASSWORD always wins over legacy config.yaml sudo_password.
    monkeypatch.setenv("SUDO_PASSWORD", "from-dotenv")
    _mirror_config_to_env(
        {"terminal": {"backend": "docker"}}, {"terminal": {"backend": "docker", "sudo_password": "from-config"}}, True,
    )
    assert os.environ["SUDO_PASSWORD"] == "from-dotenv"


def test_terminal_scope_keeps_cwd_tilde_unexpanded_for_hosted_scopes():
    from terminal_backends.terminal_scope import _apply_terminal_mapping

    scope: dict[str, str] = {}
    _apply_terminal_mapping(scope, {"env_type": "local", "cwd": "~/sandbox-proj"})
    assert scope["TERMINAL_ENV"] == "local"
    assert scope["TERMINAL_CWD"] == "~/sandbox-proj"


def test_env_example_has_no_uncommented_terminal_settings():
    """Fresh installs copying .env.example must not seed active non-secret TERMINAL_* overrides."""
    env_example = Path(__file__).resolve().parents[2] / ".env.example"
    active_terminal_lines = [
        line.strip()
        for line in env_example.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#") and line.lstrip().startswith("TERMINAL_")
    ]
    assert active_terminal_lines == []
