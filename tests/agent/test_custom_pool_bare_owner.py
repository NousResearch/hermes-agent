"""A bare ``provider: custom`` model and a named custom provider on one base_url are two accounts:
neither may seed, resolve, keep or restore the other's credential-pool key (#124527, #124593)."""

from __future__ import annotations

import json

import pytest

URL = "https://llm.example/v1"
MAIN_KEY = "main-key-AAAA1111"
SECOND_KEY = "second-key-BBBB2222"


def _home(tmp_path, monkeypatch, config):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for var in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "OPENAI_BASE_URL", "CUSTOM_BASE_URL", "OPENROUTER_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")


def test_named_key_env_provider_never_gets_the_main_models_key(tmp_path, monkeypatch):
    """The issue's config: the model's key must not be seeded into the named provider's pool."""
    monkeypatch.setenv("SECOND_KEY", SECOND_KEY)
    _home(tmp_path, monkeypatch, {
        "model": {"provider": "custom", "base_url": URL, "default": "m", "api_key": MAIN_KEY},
        "providers": {"second": {"name": "Second account", "api": URL, "key_env": "SECOND_KEY", "default_model": "m"}},
    })
    from agent.credential_pool import load_pool
    from hermes_cli.runtime_provider import resolve_runtime_provider

    assert resolve_runtime_provider(requested="second")["api_key"] == SECOND_KEY
    assert resolve_runtime_provider(requested="custom")["api_key"] == MAIN_KEY
    assert MAIN_KEY not in {row.access_token for row in load_pool("custom:second-account").entries()}


@pytest.mark.parametrize(("requested", "key", "pool"), [("custom", MAIN_KEY, "custom:own"),
                                                         ("Second", SECOND_KEY, "custom:second")])
def test_agent_keeps_its_own_pool_when_a_sibling_is_listed_first(tmp_path, monkeypatch, requested, key, pool):
    """AIAgent built from the resolver keeps the runtime's own pool past the init gate."""
    _home(tmp_path, monkeypatch, {
        "model": {"provider": "custom", "base_url": URL, "default": "m", "api_key": MAIN_KEY},
        "custom_providers": [{"name": "Second", "base_url": URL, "api_key": SECOND_KEY},
                             {"name": "Own", "base_url": URL, "api_key": MAIN_KEY}],
    })
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from run_agent import AIAgent

    rt = resolve_runtime_provider(requested=requested)
    agent = AIAgent(model="m", provider=rt["provider"], base_url=rt["base_url"], api_key=rt["api_key"],
                    api_mode=rt.get("api_mode"), requested_provider=rt.get("requested_provider") or requested,
                    credential_pool=rt.get("credential_pool"), quiet_mode=True, skip_context_files=True,
                    skip_memory=True)
    assert agent.api_key == key
    assert getattr(agent._credential_pool, "provider", None) == pool


def test_placeholder_api_key_beside_the_shared_key_env_keeps_the_entry_as_owner(tmp_path, monkeypatch):
    """A placeholder ``api_key`` is never seeded beside ``key_env``, so it does not make the entry another
    account: the bare route keeps the entry's pool (and its backup rows)."""
    monkeypatch.setenv("ACCOUNT_KEY", MAIN_KEY)
    _home(tmp_path, monkeypatch, {
        "model": {"provider": "custom", "base_url": URL, "default": "m", "key_env": "ACCOUNT_KEY"},
        "custom_providers": [{"name": "Own", "base_url": URL, "api_key": "dummy", "key_env": "ACCOUNT_KEY"}],
    })
    from agent.custom_entry_pool import bare_custom_owner

    assert (bare_custom_owner(URL) or ("",))[0] == "own"


def test_bare_custom_with_own_key_rejects_same_url_durable_provider_pool(tmp_path, monkeypatch):
    """A durable ``providers.<key>`` pool for another account is rejected by the init pool gate."""
    _home(tmp_path, monkeypatch, {
        "model": {"provider": "custom", "base_url": URL, "default": "m", "api_key": MAIN_KEY},
        "providers": {"second": {"name": "Second", "base_url": URL, "api_key": SECOND_KEY}},
    })
    from agent.credential_pool import CredentialPool, PooledCredential
    from run_agent import AIAgent

    entry = PooledCredential(id="s1", provider="second", label="Second", auth_type="api_key",
                             priority=0, access_token=SECOND_KEY, source="config:second", base_url=URL)
    agent = AIAgent(model="m", provider="custom", requested_provider="custom", base_url=URL, api_key=MAIN_KEY,
                    credential_pool=CredentialPool("second", [entry]), quiet_mode=True,
                    skip_context_files=True, skip_memory=True)
    assert agent._credential_pool is None


def test_named_custom_agent_rejects_sibling_same_url_pool(tmp_path, monkeypatch):
    """A named custom runtime never accepts a sibling account's pool on the same URL."""
    _home(tmp_path, monkeypatch, {
        "model": {"provider": "custom", "base_url": URL, "default": "m"},
        "providers": {
            "first": {"name": "First", "base_url": URL, "api_key": MAIN_KEY},
            "second": {"name": "Second", "base_url": URL, "api_key": SECOND_KEY},
        },
    })
    from agent.credential_pool import CredentialPool, PooledCredential
    from run_agent import AIAgent

    first_entry = PooledCredential(id="f1", provider="first", label="First", auth_type="api_key",
                                   priority=0, access_token=MAIN_KEY, source="config:first", base_url=URL)
    second_entry = PooledCredential(id="s1", provider="second", label="Second", auth_type="api_key",
                                    priority=0, access_token=SECOND_KEY, source="config:second", base_url=URL)
    wrong = AIAgent(model="m", provider="custom", requested_provider="custom:second", base_url=URL,
                    api_key=SECOND_KEY, credential_pool=CredentialPool("first", [first_entry]),
                    quiet_mode=True, skip_context_files=True, skip_memory=True)
    own = AIAgent(model="m", provider="custom", requested_provider="custom:second", base_url=URL,
                  api_key=SECOND_KEY, credential_pool=CredentialPool("second", [second_entry]),
                  quiet_mode=True, skip_context_files=True, skip_memory=True)
    assert wrong._credential_pool is None
    assert getattr(own._credential_pool, "provider", None) == "second"
