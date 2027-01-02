"""Credential env vars must not wipe platform settings that live in config.yaml.

When a platform's credentials are in ``.env``, its ``EnvCred`` row copies env
values into ``PlatformConfig.extra``. A setting whose env var is unset must keep
the config.yaml value instead of being reset to "" or a hardcoded default.
Drives the real ``load_gateway_config`` against a temp HERMES_HOME.
"""

import os

import pytest

from gateway.config import Platform, load_gateway_config

# platform, credential env, extra key, config.yaml value, env var for that key, env value, expected env result
CASES = [
    (
        "bluebubbles", {"BLUEBUBBLES_SERVER_URL": "http://127.0.0.1:1234", "BLUEBUBBLES_PASSWORD": "bb-pw"},
        "webhook_path", "/yaml-webhook", "BLUEBUBBLES_WEBHOOK_PATH", "/env-webhook", "/env-webhook",
    ),
    (
        "mattermost", {"MATTERMOST_TOKEN": "mm-token"},
        "url", "https://yaml.example.org", "MATTERMOST_URL", "https://env.example.org", "https://env.example.org",
    ),
    (
        "bluebubbles", {"BLUEBUBBLES_SERVER_URL": "http://127.0.0.1:1234", "BLUEBUBBLES_PASSWORD": "bb-pw"},
        "send_read_receipts", False, "BLUEBUBBLES_SEND_READ_RECEIPTS", "true", True,
    ),
    (
        "matrix", {"MATRIX_ACCESS_TOKEN": "syt_token", "MATRIX_HOMESERVER": "https://matrix.example.org"},
        "encryption", True, "MATRIX_ENCRYPTION", "false", False,
    ),
]

_PREFIXES = ("BLUEBUBBLES_", "MATTERMOST_", "MATRIX_", "GATEWAY_RELAY")


def _home(monkeypatch, tmp_path, env):
    for name in list(os.environ):
        if name.startswith(_PREFIXES):
            monkeypatch.delenv(name, raising=False)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return home


def _load(monkeypatch, tmp_path, platform, cred_env, key, yaml_value, extra_env):
    home = _home(monkeypatch, tmp_path, {**cred_env, **extra_env})
    yaml_literal = str(yaml_value).lower() if isinstance(yaml_value, bool) else f'"{yaml_value}"'
    (home / "config.yaml").write_text(
        f"platforms:\n  {platform}:\n    extra:\n      {key}: {yaml_literal}\n", encoding="utf-8"
    )
    return load_gateway_config().platforms[Platform(platform)]


@pytest.mark.parametrize("platform,cred_env,key,yaml_value,env_name,env_value,env_result", CASES)
def test_yaml_setting_survives_when_its_env_var_is_unset(
    platform, cred_env, key, yaml_value, env_name, env_value, env_result, tmp_path, monkeypatch
):
    cfg = _load(monkeypatch, tmp_path, platform, cred_env, key, yaml_value, {})

    assert cfg.enabled is True
    assert cfg.extra[key] == yaml_value


@pytest.mark.parametrize("platform,cred_env,key,yaml_value,env_name,env_value,env_result", CASES)
def test_env_value_still_beats_yaml_when_set(
    platform, cred_env, key, yaml_value, env_name, env_value, env_result, tmp_path, monkeypatch
):
    cfg = _load(monkeypatch, tmp_path, platform, cred_env, key, yaml_value, {env_name: env_value})

    assert cfg.extra[key] == env_result
    assert cfg.extra[key] != yaml_value


def test_yaml_port_string_is_converted_when_env_is_unset(tmp_path, monkeypatch):
    cfg = _load(
        monkeypatch, tmp_path, "bluebubbles",
        {"BLUEBUBBLES_SERVER_URL": "http://127.0.0.1:1234", "BLUEBUBBLES_PASSWORD": "bb-pw"},
        "webhook_port", "9999", {},
    )

    assert cfg.extra["webhook_port"] == 9999


def test_yaml_port_garbage_uses_the_converter_default(tmp_path, monkeypatch):
    cfg = _load(
        monkeypatch, tmp_path, "bluebubbles",
        {"BLUEBUBBLES_SERVER_URL": "http://127.0.0.1:1234", "BLUEBUBBLES_PASSWORD": "bb-pw"},
        "webhook_port", "not-a-port", {},
    )

    assert cfg.extra["webhook_port"] == 8645


def test_yaml_quoted_bool_is_converted_when_env_is_unset(tmp_path, monkeypatch):
    cfg = _load(
        monkeypatch, tmp_path, "bluebubbles",
        {"BLUEBUBBLES_SERVER_URL": "http://127.0.0.1:1234", "BLUEBUBBLES_PASSWORD": "bb-pw"},
        "send_read_receipts", "true", {},
    )

    assert cfg.extra["send_read_receipts"] is True


def test_yaml_native_bool_survives_a_string_converter(tmp_path, monkeypatch):
    cfg = _load(
        monkeypatch, tmp_path, "bluebubbles",
        {"BLUEBUBBLES_SERVER_URL": "http://127.0.0.1:1234", "BLUEBUBBLES_PASSWORD": "bb-pw"},
        "require_mention", False, {},
    )

    assert cfg.extra["require_mention"] is False
