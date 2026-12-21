"""#154360 part A: Anthropic model discovery at an Azure Foundry endpoint takes a pool key
together with the route it is bound to, and sends it only where that route admits it: origin AND
path, so tenants sharing one Foundry origin stay separate, and an exchanged key goes only to its own
endpoint. Discovery used to pick the row by origin (``anthropic_foundry_key``) and send the bare key
to the caller's URL (``_fetch_anthropic_models``). Real pool and config in the test HERMES_HOME;
only the HTTP read is recorded.
"""

from __future__ import annotations

import json

import pytest

import providers
from agent.credential_pool import PooledCredential, write_credential_pool
from hermes_cli import models as m
from providers.base import ProviderProfile

FOUNDRY = "https://myres.services.ai.azure.com"
TENANT_A = FOUNDRY + "/tenant-a/anthropic"
TENANT_B = FOUNDRY + "/tenant-b/anthropic"
OTHER_RESOURCE = "https://other.services.ai.azure.com"
TENANT_A_KEY = "fake-tenant-a-key"


@pytest.fixture
def fx(tmp_path, monkeypatch):
    """A HERMES_HOME with no Claude login or Anthropic env key; returns it and the (url, headers) sent."""
    try:
        from agent.credential_pool import runtime
    except ImportError:
        runtime = None
    before = set(runtime._HELD) if runtime is not None else set()
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "auth.json").write_text(json.dumps({"version": 1, "providers": {}, "credential_pool": {}}))
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "AZURE_ANTHROPIC_KEY", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "claude").mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    calls: list[tuple[str, dict]] = []

    def record(url, timeout=None, headers=None):
        calls.append((url, dict(headers or {})))
        return {"data": [{"id": "claude-x"}]}

    monkeypatch.setattr(m, "_get_json", record)
    try:
        yield home, calls
    finally:
        if runtime is not None:
            with runtime._LOCK:
                for key in set(runtime._HELD) - before:
                    runtime._HELD.pop(key, None)


def _configure(home, base_url):
    (home / "config.yaml").write_text(json.dumps({"model": {"provider": "anthropic", "default": "claude-x", "base_url": base_url}}))


def _pool(key, base_url):
    write_credential_pool("anthropic", [PooledCredential(
        provider="anthropic", id="foundry", label="foundry", priority=0, source="manual", auth_type="api_key",
        access_token=key, base_url=base_url).to_dict()])


def _tokens(calls):
    return {v for _, h in calls for k, v in h.items() if k.lower() in ("x-api-key", "authorization")}


def test_discovery_never_sends_a_tenants_key_to_another_path_on_its_origin(fx):
    home, sent = fx
    _configure(home, TENANT_B)
    _pool(TENANT_A_KEY, TENANT_A)
    m._anthropic_catalog("anthropic", True)
    assert sent == []


def test_validation_fetch_never_sends_a_tenants_key_to_another_path_on_its_origin(fx):
    """``/model`` validation passes the URL it checks: the row's key is bound to its own path."""
    home, sent = fx
    _configure(home, TENANT_A)
    _pool(TENANT_A_KEY, TENANT_A)
    listed = m._fetch_anthropic_models(base_url=TENANT_B)
    assert sent == []
    assert listed is None


def test_discovery_sends_a_rows_key_to_its_own_endpoint(fx):
    home, sent = fx
    _configure(home, TENANT_A)
    _pool(TENANT_A_KEY, TENANT_A)
    m._anthropic_catalog("anthropic", True)
    assert sent and all(url.startswith(TENANT_A + "/v1/models") for url, _ in sent)
    assert _tokens(sent) == {TENANT_A_KEY}


def test_discovery_never_sends_an_exchanged_key_to_the_callers_endpoint(fx, monkeypatch):
    """A row recorded for the resource host whose preparation names another declared resource: the
    exchanged key is bound there, so discovery at the configured host sends neither it nor the grant."""
    from providers.base import PoolRuntimeCredential

    class Exchanging(ProviderProfile):
        def prepare_pool_entry(self, entry, api_key):
            return PoolRuntimeCredential("fake-derived-bearer", OTHER_RESOURCE)

    profile = Exchanging(name="anthropic", base_url="https://api.anthropic.com",
                         credential_pool_base_urls=(FOUNDRY, OTHER_RESOURCE))
    original = providers.get_provider_profile
    monkeypatch.setattr(providers, "get_provider_profile", lambda name: profile if name == "anthropic" else original(name))
    home, sent = fx
    _configure(home, FOUNDRY)
    _pool("fake-foundry-grant", FOUNDRY)
    m._anthropic_catalog("anthropic", True)
    assert not _tokens(sent) & {"fake-derived-bearer", "fake-foundry-grant"}, sent
