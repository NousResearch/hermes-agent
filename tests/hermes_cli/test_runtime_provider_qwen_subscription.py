"""Runtime resolution for the Qwen Plus/Pro subscription provider (#156945)."""

import json
import time
from types import SimpleNamespace

import pytest

from hermes_cli import runtime_provider as rp
from hermes_cli.auth_constants import QWEN_SUBSCRIPTION_AUTH_BASE_URL, QWEN_SUBSCRIPTION_BASE_URL, QWEN_SUBSCRIPTION_CLIENT_ID


def _write_creds(tmp_path, access_token="runtime-at"):
    qwen_dir = tmp_path / ".qwen"
    qwen_dir.mkdir(parents=True, exist_ok=True)
    path = qwen_dir / "subscription_credentials.json"
    path.write_text(json.dumps({
        "revision": "rev-1",
        "baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL,
        "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
        "tokens": {"access_token": access_token, "refresh_token": "rt", "token_type": "Bearer",
                   "scope": "model:invoke profile:read", "expires_in": 3600,
                   "expiresAt": int((time.time() + 3600) * 1000)},
    }), encoding="utf-8")
    return path


def test_supplied_token_keeps_the_base_url_override(monkeypatch):
    """A supplied token replaces the CLI login, not the HERMES_QWEN_SUBSCRIPTION_BASE_URL endpoint."""
    monkeypatch.setattr(rp, "_get_model_config", dict)
    monkeypatch.setenv("HERMES_QWEN_SUBSCRIPTION_BASE_URL", "https://qwen-sub-proxy.example.test/v1/")

    resolved = rp.resolve_runtime_provider(requested="qwen-subscription", explicit_api_key="fake-sub-token")

    assert (resolved["api_key"], resolved["base_url"]) == ("fake-sub-token", "https://qwen-sub-proxy.example.test/v1")
    assert resolved["provider"] == "qwen-subscription"
    assert resolved["api_mode"] == "chat_completions"


def test_auto_resolution_reads_the_cli_file(tmp_path, monkeypatch):
    path = _write_creds(tmp_path)
    monkeypatch.setattr("hermes_cli.auth._qwen_subscription_auth_path", lambda: path)
    monkeypatch.setattr(rp, "_get_model_config", dict)

    resolved = rp.resolve_runtime_provider(requested="qwen-subscription")

    assert resolved["provider"] == "qwen-subscription"
    assert resolved["api_key"] == "runtime-at"
    assert resolved["base_url"] == QWEN_SUBSCRIPTION_BASE_URL
    assert resolved["api_mode"] == "chat_completions"
    assert resolved["source"] == "qwen-cli-subscription"


def test_oauth_spec_path_carries_expiry(tmp_path, monkeypatch):
    """The auth-store rung (no pool row) stamps the token expiry on the runtime."""
    path = _write_creds(tmp_path)
    monkeypatch.setattr("hermes_cli.auth._qwen_subscription_auth_path", lambda: path)
    monkeypatch.setattr(rp, "_get_model_config", dict)

    resolved = rp._resolve_oauth_runtime("qwen-subscription", "qwen-subscription", {}, None)

    assert resolved is not None
    assert resolved["api_key"] == "runtime-at"
    assert resolved["source"] == "qwen-cli-subscription"
    assert resolved["expires_at_ms"] > int(time.time() * 1000)


@pytest.mark.parametrize("alias", ["qwen-plus", "qwen-pro", "qwen-sub", "qwen-cli-subscription"])
def test_alias_resolves_to_subscription(tmp_path, monkeypatch, alias):
    """Every advertised name selects the subscription provider, including the Qwen Pro plan name."""
    path = _write_creds(tmp_path)
    monkeypatch.setattr("hermes_cli.auth._qwen_subscription_auth_path", lambda: path)
    monkeypatch.setattr(rp, "_get_model_config", dict)

    resolved = rp.resolve_runtime_provider(requested=alias)

    assert resolved["provider"] == "qwen-subscription"
    assert resolved["api_key"] == "runtime-at"


def test_qwen_pro_alias_registered_in_both_tables():
    """Pin ``qwen-pro`` at each source. ``resolve_runtime_provider`` accepts an alias from either
    table, so the parametrized test above would still pass if one of them dropped the name."""
    import providers
    from hermes_cli.auth import _PROVIDER_ALIASES

    assert _PROVIDER_ALIASES["qwen-pro"] == "qwen-subscription"
    profile = providers.get_provider_profile("qwen-pro")
    assert profile is not None and profile.name == "qwen-subscription"
    # providers.normalize_provider must agree with auth.resolve_provider for the same
    # names: doctor's provider audit and the fallback list normalize through it.
    from hermes_cli.auth import resolve_provider
    from hermes_cli.providers import ALIASES, normalize_provider
    for alias in ("qwen-plus", "qwen-pro", "qwen-sub", "qwen-cli-subscription"):
        assert ALIASES[alias] == "qwen-subscription", alias
        assert normalize_provider(alias) == "qwen-subscription", alias
        assert resolve_provider(alias) == "qwen-subscription", alias


def test_pool_entry_defaults_to_subscription_endpoint():
    entry = SimpleNamespace(source="manual:qwen-cli-subscription")
    api_mode, base_url = rp._pool_entry_mode_and_url("qwen-subscription", entry, {}, "", "")
    assert api_mode == "chat_completions"
    assert base_url == QWEN_SUBSCRIPTION_BASE_URL


def test_pool_entry_keeps_explicit_endpoint():
    entry = SimpleNamespace(source="manual:device_code")
    api_mode, base_url = rp._pool_entry_mode_and_url(
        "qwen-subscription", entry, {}, "", "https://relay.example.test/v1")
    assert api_mode == "chat_completions"
    assert base_url == "https://relay.example.test/v1"


def test_pool_entry_simple_mode_row_registered():
    # The fixed simple-mode row pins chat_completions + the subscription endpoint for
    # pool entries; deleting it would fall through to the plugin-profile path.
    assert rp._POOL_ENTRY_SIMPLE_MODES["qwen-subscription"] == ("chat_completions", QWEN_SUBSCRIPTION_BASE_URL)
