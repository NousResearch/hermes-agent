"""A provider's ``*_BASE_URL`` override is read where its API key is (#18757).

The key came from the profile ``.env`` / secret scope while the URL came from bare ``os.getenv``,
so a URL kept only in ``.env`` (or in a secondary profile under multiplex) paired the right key
with the registry's default endpoint.
"""

from __future__ import annotations

import json
from pathlib import Path

import agent.secret_scope as ss
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

_PLAN_URL = "https://token-plan-cn.xiaomimimo.com/v1"


def _profile(tmp_path: Path) -> Path:
    home = tmp_path / "profile"
    home.mkdir()
    (home / "config.yaml").write_text(json.dumps({"model": {"provider": "xiaomi", "default": "mimo-v2.5"}}),
                                      encoding="utf-8")
    (home / ".env").write_text(f"XIAOMI_API_KEY=sk-profile-key\nXIAOMI_BASE_URL={_PLAN_URL}\n", encoding="utf-8")
    return home


def test_multiplexed_profile_credentials_use_its_scoped_base_url(tmp_path, monkeypatch):
    from hermes_cli.auth import resolve_api_key_provider_credentials

    monkeypatch.delenv("XIAOMI_API_KEY", raising=False)
    monkeypatch.delenv("XIAOMI_BASE_URL", raising=False)
    home = _profile(tmp_path)
    ss.set_multiplex_active(True)
    home_token = set_hermes_home_override(str(home))
    try:
        scope_token = ss.set_secret_scope(ss.build_profile_secret_scope(home))
        try:
            creds = resolve_api_key_provider_credentials("xiaomi")
        finally:
            ss.reset_secret_scope(scope_token)
    finally:
        reset_hermes_home_override(home_token)
        ss.set_multiplex_active(False)
    assert (creds["api_key"], creds["base_url"]) == ("sk-profile-key", _PLAN_URL)


def test_runtime_with_explicit_key_uses_dotenv_base_url(tmp_path, monkeypatch):
    from hermes_cli.runtime_provider import resolve_runtime_provider

    monkeypatch.delenv("XIAOMI_API_KEY", raising=False)
    monkeypatch.delenv("XIAOMI_BASE_URL", raising=False)
    home_token = set_hermes_home_override(str(_profile(tmp_path)))
    try:
        runtime = resolve_runtime_provider(requested="xiaomi", explicit_api_key="sk-launch-key")
    finally:
        reset_hermes_home_override(home_token)
    assert (runtime["provider"], runtime["base_url"]) == ("xiaomi", _PLAN_URL)
