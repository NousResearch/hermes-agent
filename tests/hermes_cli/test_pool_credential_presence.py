"""A credential that lives only in the auth.json pool reads as set on every diagnostic surface.

``hermes auth add`` and OAuth logins store keys in the credential pool, which runtime resolution
reads; ``hermes status``, ``hermes debug`` and ``hermes auth status openrouter`` used to answer from
the env var alone and call a working provider "not set" / "logged out" (#20675, #60106, #95878).
"""

import json
from types import SimpleNamespace

import pytest

_POOL = {
    "openrouter": [{"id": "or1", "label": "main", "auth_type": "api_key", "priority": 0,
                    "source": "manual", "access_token": "sk-or-v1-" + "a" * 40}],
    "deepseek": [{"id": "ds1", "label": "main", "auth_type": "api_key", "priority": 0,
                  "source": "manual", "access_token": "sk-" + "b" * 32}],
    "anthropic": [{"id": "an1", "label": "main", "auth_type": "api_key", "priority": 0,
                   "source": "manual", "access_token": "sk-ant-api03-" + "e" * 40}],
    # A persisted env reference whose variable is gone carries no secret: still "not set".
    "zai": [{"id": "z1", "label": "GLM_API_KEY", "auth_type": "api_key", "priority": 0,
             "source": "env:GLM_API_KEY", "access_token": ""}],
}


@pytest.fixture
def pool_only_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for var in ("OPENROUTER_API_KEY", "DEEPSEEK_API_KEY", "GLM_API_KEY", "ZAI_API_KEY", "Z_AI_API_KEY",
                "ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": _POOL}), encoding="utf-8")
    return tmp_path


def test_auth_status_openrouter_reports_pool_key_as_logged_in(pool_only_home, capsys):
    from hermes_cli.auth_commands import auth_status_command

    auth_status_command(SimpleNamespace(provider="openrouter"))

    assert capsys.readouterr().out.splitlines()[0] == "openrouter: logged in"


def test_status_and_debug_rows_count_pool_credentials(pool_only_home, capsys):
    from hermes_cli import dump, status_auth

    status_auth._render_api_keys(None)
    rows = {line.split()[0]: line for line in capsys.readouterr().out.splitlines() if line.startswith("  ")}
    debug = {line.split()[0]: line for line in dump._api_key_lines(show_keys=False)}

    assert all("✓ (auth pool)" in rows[name] for name in ("OpenRouter", "DeepSeek", "Anthropic"))
    assert debug["deepseek"].endswith("set (auth pool)")
    # A provider whose only pool row is an emptied env reference still reads as missing.
    assert "✗" in rows["Z.AI"] and debug["zai"].endswith("not set")


def test_doctor_reads_a_pool_only_openrouter_key_like_the_runtime(pool_only_home, monkeypatch):
    """Doctor's config check and its OpenRouter connectivity probe read the env var only, so a
    `hermes auth add openrouter` key failed "no API key is configured" and probed as not configured."""
    import httpx
    from hermes_cli import doctor_config, doctor_connectivity

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config_path = pool_only_home / "config.yaml"
    config_path.write_text("model:\n  provider: openrouter\n  default: anthropic/claude-sonnet-4\n", encoding="utf-8")
    sent = []
    monkeypatch.setattr(httpx, "get", lambda url, headers=None, **kw: sent.append(headers) or SimpleNamespace(status_code=200))
    issues: list = []

    doctor_config._validate_model_config(config_path, issues)
    probe = doctor_connectivity._probe_openrouter()

    assert not [i for i in issues if "No credentials found for provider 'openrouter'" in i]
    assert sent == [{"Authorization": "Bearer " + _POOL["openrouter"][0]["access_token"]}]
    assert "✓" in probe.lines[0][0] and not probe.issues
