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


@pytest.mark.parametrize(("own_entry", "header"), [(False, None), (True, "own")])
def test_bare_route_sends_only_its_own_entrys_extra_headers(tmp_path, monkeypatch, own_entry, header):
    """A sibling account's extra_headers never ride with the bare route's own key: the bare owner's
    headers go out, and none when every same-URL entry is another account's."""
    custom = [{"name": "Second", "base_url": URL, "api_key": SECOND_KEY, "extra_headers": {"X-Account": "second"}}]
    if own_entry:
        custom.append({"name": "Own", "base_url": URL, "api_key": MAIN_KEY, "extra_headers": {"X-Account": "own"}})
    _home(tmp_path, monkeypatch, {"model": {"provider": "custom", "base_url": URL, "default": "m", "api_key": MAIN_KEY},
                                  "custom_providers": custom})
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from run_agent import AIAgent

    rt = resolve_runtime_provider(requested="custom")
    agent = AIAgent(model="m", provider=rt["provider"], base_url=rt["base_url"], api_key=rt["api_key"],
                    api_mode=rt.get("api_mode"), requested_provider=rt.get("requested_provider") or "custom",
                    credential_pool=rt.get("credential_pool"), quiet_mode=True, skip_context_files=True,
                    skip_memory=True)
    assert agent.api_key == MAIN_KEY
    assert (agent._client_kwargs.get("default_headers") or {}).get("X-Account") == header
    from agent.anthropic_adapter import _custom_provider_extra_headers
    from agent.auxiliary_client import resolve_provider_client

    assert _custom_provider_extra_headers(URL, rt["provider"], "custom").get("X-Account") == header
    vision, _ = resolve_provider_client("custom", "m", explicit_base_url=rt["base_url"], explicit_api_key=rt["api_key"],
                                        main_runtime={**rt, "requested_provider": "custom"}, is_vision=True)
    assert vision is not None and vision.api_key == MAIN_KEY
    assert dict(vision.default_headers).get("X-Account") == header
    # An explicit override with the sibling's key at the same URL is that account's request, not the bare route's.
    other, _ = resolve_provider_client("custom", "m", explicit_base_url=rt["base_url"], explicit_api_key=SECOND_KEY,
                                       main_runtime={**rt, "requested_provider": "custom"}, is_vision=True)
    assert other is not None and dict(other.default_headers).get("X-Account") == "second"



def test_bare_route_carrying_a_siblings_key_sends_that_siblings_headers(tmp_path, monkeypatch):
    """The bare-owner header rule follows the key actually sent: a bare runtime carrying a same-URL
    sibling's key (delegation, a fallback rung) sends that sibling's headers, never the owner's."""
    _home(tmp_path, monkeypatch, {
        "model": {"provider": "custom", "base_url": URL, "default": "m", "api_key": MAIN_KEY},
        "custom_providers": [{"name": "Second", "base_url": URL, "api_key": SECOND_KEY, "extra_headers": {"X-Account": "second"}},
                             {"name": "Own", "base_url": URL, "api_key": MAIN_KEY, "extra_headers": {"X-Account": "own"}}]})
    from agent.anthropic_adapter import _custom_provider_extra_headers
    from run_agent import AIAgent

    for key, header in ((SECOND_KEY, "second"), (MAIN_KEY, "own")):
        agent = AIAgent(model="m", provider="custom", requested_provider="custom", base_url=URL, api_key=key,
                        api_mode="chat_completions", quiet_mode=True, skip_context_files=True, skip_memory=True)
        assert (agent._client_kwargs.get("default_headers") or {}).get("X-Account") == header, key
        assert _custom_provider_extra_headers(URL, "custom", "custom", key).get("X-Account") == header, key



def test_explicit_key_aux_client_on_a_shared_url_sends_that_keys_entrys_headers(tmp_path, monkeypatch):
    """An aux custom client given an explicit key (a fallback rung on the model's URL) sends the headers
    of the entry holding that key, not the first same-URL entry's."""
    _home(tmp_path, monkeypatch, {
        "model": {"provider": "custom", "base_url": URL, "default": "m", "api_key": MAIN_KEY},
        "custom_providers": [{"name": "Own", "base_url": URL, "api_key": MAIN_KEY, "extra_headers": {"X-Account": "own"}},
                             {"name": "Second", "base_url": URL, "api_key": SECOND_KEY, "extra_headers": {"X-Account": "second"}}]})
    from agent.auxiliary_client import resolve_provider_client

    for key, header in ((SECOND_KEY, "second"), (MAIN_KEY, "own")):
        client, _ = resolve_provider_client("custom", "m", explicit_base_url=URL, explicit_api_key=key)
        assert client is not None and client.api_key == key
        assert dict(client.default_headers).get("X-Account") == header, key

def test_bare_anthropic_wire_aux_client_sends_the_bare_owners_headers(tmp_path, monkeypatch):
    """The aux Anthropic-wire wrap of a bare route sends the headers its OpenAI-wire client gets."""
    _home(tmp_path, monkeypatch, {
        "model": {"provider": "custom", "base_url": URL, "default": "m", "api_key": MAIN_KEY, "api_mode": "anthropic_messages"},
        "custom_providers": [{"name": "Second", "base_url": URL, "api_key": SECOND_KEY, "extra_headers": {"X-Account": "second"}},
                             {"name": "Own", "base_url": URL, "api_key": MAIN_KEY, "extra_headers": {"X-Account": "own"}}]})
    import agent.anthropic_adapter as adapter
    from agent.auxiliary_client import resolve_provider_client

    seen = []
    real = adapter.build_anthropic_client
    monkeypatch.setattr(adapter, "build_anthropic_client", lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])
    rt = {"provider": "custom", "requested_provider": "custom", "base_url": URL, "api_key": MAIN_KEY,
          "api_mode": "anthropic_messages"}
    client, _ = resolve_provider_client("custom", "m", explicit_base_url=URL, explicit_api_key=MAIN_KEY,
                                        main_runtime=rt, is_vision=True, api_mode="anthropic_messages")
    assert client is not None and seen
    assert dict(seen[-1]._custom_headers).get("X-Account") == "own"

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
