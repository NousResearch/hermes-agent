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
}


@pytest.fixture
def pool_only_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for var in ("OPENROUTER_API_KEY", "DEEPSEEK_API_KEY", "GLM_API_KEY", "ZAI_API_KEY", "Z_AI_API_KEY"):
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

    assert "✓ (auth pool)" in rows["OpenRouter"] and "✓ (auth pool)" in rows["DeepSeek"]
    assert debug["deepseek"].endswith("set (auth pool)")
    # A provider with neither an env var nor a pool entry still reads as missing.
    assert "✗" in rows["Z.AI"] and debug["zai"].endswith("not set")
