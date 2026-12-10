"""Regression test for #17929: AIAgent.__init__ should try fallback_model
when primary provider credentials are exhausted."""
import pytest
from unittest.mock import patch, MagicMock
from providers.base import ProviderProfile
from run_agent import AIAgent


def _make_tool_defs():
    return [{"type": "function", "function": {"name": "web_search",
             "description": "search", "parameters": {"type": "object", "properties": {}}}}]


def _mock_client(api_key="fb-key-1234567890", base_url="https://fb.example.com/v1"):
    c = MagicMock()
    c.api_key = api_key
    c.base_url = base_url
    c._default_headers = None
    return c


@pytest.mark.parametrize("policy, expected", [("normal", None), (None, "priority"), ("invalid", "priority")])
def test_init_tries_fallback_when_primary_returns_none(policy, expected):
    """When resolve_provider_client returns None for primary but succeeds for
    a fallback entry, __init__ should NOT raise RuntimeError. The rung's own
    ``service_tier_override`` applies to its wire and its primary snapshot."""
    fb = _mock_client()

    def fake_resolve(provider, model=None, raw_codex=False,
                     explicit_base_url=None, explicit_api_key=None):
        if provider == "tencent-token-plan":
            return fb, "kimi2.5"
        return None, None  # primary exhausted

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=fake_resolve), \
         patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):

        agent = AIAgent(
            provider="alibaba-coding-plan",
            model="qwen3.6-plus",
            api_key=None,
            base_url=None,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=[{"provider": "tencent-token-plan", "model": "kimi2.5", "service_tier_override": policy}],
            request_overrides={"extra_body": {"service_tier": "priority", "store": False}},
        )
        assert agent.provider == "tencent-token-plan"
        assert agent.model == "kimi2.5"
        assert agent._fallback_activated is True
        wire = agent._build_api_kwargs([{"role": "user", "content": "fixture"}])
        assert wire["extra_body"].get("service_tier") == expected
        assert wire["extra_body"]["store"] is False
        assert agent.request_overrides["extra_body"]["service_tier"] == "priority"
        assert agent._primary_runtime["fallback_service_tier_override"] == (
            "normal" if policy == "normal" else None)


def test_init_raises_when_no_fallback_configured():
    """When primary returns None and no fallback is set, should raise."""
    with patch("agent.auxiliary_client.resolve_provider_client", return_value=(None, None)), \
         patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):

        with pytest.raises(RuntimeError, match="no API key was found"):
            AIAgent(
                provider="alibaba-coding-plan",
                model="qwen3.6-plus",
                api_key=None,
                base_url=None,
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
                fallback_model=None,
            )


def test_init_tries_fallback_when_openrouter_pool_exhausted():
    """Regression: an exhausted ``openrouter`` pool (single credential entry
    in 429-cooldown) must still reach fallback_providers at init.

    Before the fix, the init-time fallback block was nested inside the
    ``_explicit not in {auto, openrouter, custom}`` guard, so the default
    openrouter setup skipped the chain entirely and raised the misleading
    "No LLM provider configured" RuntimeError (2026-08-23 outage).
    """
    fb = _mock_client(api_key="local-key-1234567890",
                      base_url="http://127.0.0.1:11434/v1")

    def fake_resolve(provider, model=None, raw_codex=False,
                     explicit_base_url=None, explicit_api_key=None):
        if provider == "custom" and explicit_base_url:
            return fb, "qwen3.5:4b"
        return None, None  # openrouter pool exhausted

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=fake_resolve), \
         patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):

        agent = AIAgent(
            provider="openrouter",
            model="z-ai/glm-5.2:free",
            api_key=None,
            base_url=None,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=[
                {"provider": "openrouter", "model": "poolside/laguna-s-2.1:free"},
                {"provider": "custom", "model": "qwen3.5:4b",
                 "base_url": "http://127.0.0.1:11434/v1"},
            ],
        )
        assert agent.provider == "custom"
        assert agent.model == "qwen3.5:4b"
        assert agent._fallback_activated is True


def test_init_openrouter_exhausted_without_chain_keeps_generic_error():
    """openrouter exhausted + no usable fallback keeps the generic
    'No LLM provider configured' error (not the named-provider one)."""
    with patch("agent.auxiliary_client.resolve_provider_client", return_value=(None, None)), \
         patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):

        with pytest.raises(RuntimeError, match="No LLM provider configured"):
            AIAgent(
                provider="openrouter",
                model="z-ai/glm-5.2:free",
                api_key=None,
                base_url=None,
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
                fallback_model=[{"provider": "openrouter",
                                 "model": "poolside/laguna-s-2.1:free"}],
            )


class _PerModelWireProfile(ProviderProfile):
    """A relay whose Responses-default profile serves ``gpt-5-mini`` on Chat Completions."""

    def api_mode_for_model(self, model, *, api_key=None):
        return "chat_completions" if model == "gpt-5-mini" else None


_RELAY = _PerModelWireProfile(name="acme-relay", base_url="https://api.acme-relay.test",
                              api_mode="codex_responses")


def test_init_fallback_recomputes_api_mode_for_per_model_profile_exception():
    """#46527: Nous primary (api_mode=codex_responses, no creds) -> a fallback whose profile
    serves gpt-5-mini on chat completions must end up with api_mode=chat_completions,
    not codex_responses.

    The fallback profile's ``api_mode_for_model`` names gpt-5-mini as an exception that uses
    Chat Completions, not the Responses API. Before the fix, ``agent.api_mode`` stayed
    ``"codex_responses"`` after the init-time fallback activated, so every request
    for the fallback model went out via the Responses API and silently returned no
    reasoning/thinking content.
    """
    import providers

    fb_client = _mock_client(base_url="https://api.acme-relay.test")
    real_get_profile = providers.get_provider_profile

    def fake_resolve(provider, model=None, raw_codex=False,
                     explicit_base_url=None, explicit_api_key=None):
        if provider == "acme-relay":
            return fb_client, "gpt-5-mini"
        return None, None  # primary (nous) has no usable credentials

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=fake_resolve), \
         patch("providers.get_provider_profile",
               side_effect=lambda name: _RELAY if name == "acme-relay" else real_get_profile(name)), \
         patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):

        agent = AIAgent(
            provider="nous",
            model="gpt-5.4-mini",
            api_mode="codex_responses",
            api_key=None,
            base_url=None,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=[{"provider": "acme-relay", "model": "gpt-5-mini"}],
        )

        assert agent.provider == "acme-relay"
        assert agent.model == "gpt-5-mini"
        assert agent._fallback_activated is True
        assert agent.api_mode == "chat_completions"


def test_init_fallback_keeps_codex_responses_for_openai_codex():
    """#46527: Nous primary (api_mode=codex_responses, no creds) -> openai-codex
    fallback must keep api_mode=codex_responses (openai-codex always uses the
    Responses API)."""
    fb_client = _mock_client(base_url="https://chatgpt.com/backend-api/codex")

    def fake_resolve(provider, model=None, raw_codex=False,
                     explicit_base_url=None, explicit_api_key=None):
        if provider == "openai-codex":
            return fb_client, "gpt-5.4-mini"
        return None, None

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=fake_resolve), \
         patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):

        agent = AIAgent(
            provider="nous",
            model="gpt-5.4-mini",
            api_mode="codex_responses",
            api_key=None,
            base_url=None,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=[{"provider": "openai-codex", "model": "gpt-5.4-mini"}],
        )

        assert agent.provider == "openai-codex"
        assert agent.model == "gpt-5.4-mini"
        assert agent._fallback_activated is True
        assert agent.api_mode == "codex_responses"


@pytest.mark.parametrize(("entry_mode", "expected"), [(None, "codex_responses"), ("chat_completions", "chat_completions")])
def test_init_fallback_xai_oauth_api_mode_matches_per_turn(entry_mode, expected):
    """An init-time xai-oauth fallback lands on Responses like a Grok primary (#54671), while an
    entry's explicit ``api_mode`` still wins, as it does on the per-turn path."""
    fb_client = _mock_client(base_url="https://api.x.ai/v1")
    entry = {"provider": "xai-oauth", "model": "grok-4.5", **({"api_mode": entry_mode} if entry_mode else {})}

    def fake_resolve(provider, model=None, raw_codex=False,
                     explicit_base_url=None, explicit_api_key=None):
        return (fb_client, "grok-4.5") if provider == "xai-oauth" else (None, None)

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=fake_resolve), \
         patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
        agent = AIAgent(provider="nous", model="gpt-5.4-mini", api_key=None, base_url=None, quiet_mode=True,
                        skip_context_files=True, skip_memory=True, fallback_model=[entry])

    assert (agent.provider, agent._fallback_activated) == ("xai-oauth", True)
    assert agent.api_mode == expected


def test_init_fallback_to_anthropic_builds_the_native_client():
    """#141486 / #150445: openai-codex primary (quota exhausted, no usable creds) -> an anthropic
    fallback recomputes api_mode to anthropic_messages, so init must build the native Anthropic
    client like the per-turn fallback does. Before the fix it kept the OpenAI-wire client and
    never set ``_anthropic_api_key``, so ``_snapshot_primary_runtime`` raised AttributeError and
    the agent (e.g. a managed kanban worker) died during construction."""
    fb_client = _mock_client(api_key="sk-ant-fallback-1234567890", base_url="https://api.anthropic.com")
    anthropic_client = MagicMock(name="anthropic_client")

    def fake_resolve(provider, model=None, raw_codex=False,
                     explicit_base_url=None, explicit_api_key=None):
        if provider == "anthropic":
            return fb_client, "claude-opus-4-6"
        return None, None  # openai-codex primary: quota exhausted

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=fake_resolve), \
         patch("agent.anthropic_adapter.build_anthropic_client", return_value=anthropic_client) as build, \
         patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):

        agent = AIAgent(
            provider="openai-codex",
            model="gpt-5.4",
            api_key=None,
            base_url=None,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=[{"provider": "anthropic", "model": "claude-opus-4-6"}],
        )

        assert agent.provider == "anthropic"
        assert agent._fallback_activated is True
        assert agent.api_mode == "anthropic_messages"
        assert agent._anthropic_client is anthropic_client
        assert agent.client is None
        assert build.call_args.args[:2] == ("sk-ant-fallback-1234567890", "https://api.anthropic.com")
        assert agent._primary_runtime["api_mode"] == "anthropic_messages"
        assert agent._primary_runtime["anthropic_api_key"] == "sk-ant-fallback-1234567890"
        assert agent._primary_runtime["anthropic_base_url"] == "https://api.anthropic.com"


def test_init_anthropic_fallback_snapshots_the_routed_base_url():
    """#150445: init fallback must retain the resolved endpoint, not the dead primary's URL.

    The native SDK can be built successfully while agent.base_url stays at the exhausted
    Codex route's None and _primary_runtime therefore snapshots the wrong endpoint.
    """
    fallback_url = "https://api.anthropic.com"
    fb_client = _mock_client(api_key="sk-ant-fallback-1234567890", base_url=fallback_url)

    def fake_resolve(provider, model=None, raw_codex=False,
                     explicit_base_url=None, explicit_api_key=None):
        if provider == "anthropic":
            return fb_client, "claude-opus-4-6"
        return None, None  # exhausted Codex primary

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=fake_resolve), \
         patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()), \
         patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
        agent = AIAgent(
            provider="openai-codex",
            model="gpt-5.4",
            api_key=None,
            base_url=None,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=[{"provider": "anthropic", "model": "claude-opus-4-6"}],
        )

    assert agent.base_url == fallback_url
    assert agent._primary_runtime["base_url"] == fallback_url


@pytest.mark.parametrize("rung, model, base_url, native_client", [
    ("anthropic", "claude-sonnet-4-5", "https://api.anthropic.com", True),
    ("openrouter", "anthropic/claude-sonnet-4.5", "https://openrouter.ai/api/v1", False),
])
def test_init_fallback_rung_owns_its_client_pool_and_prompt_caching(
        tmp_path, monkeypatch, rung, model, base_url, native_client):
    """#150445, end to end with the real router and client builders (no request is sent).

    A signed-out Codex primary falls back to a keyed Claude rung: the rung's own client and
    endpoint are bound, the Codex pool the caller passed must not stay bound (401/429 recovery
    would rotate the dead primary's accounts), and caching is decided for the rung. On main the
    Anthropic rung crashed in the runtime snapshot; both rungs started with caching off.
    """
    from agent.credential_pool import CredentialPool
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    key = f"sk-{rung}-test-key-0123456789abcdef"

    with patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}):
        agent = AIAgent(
            provider="openai-codex", model="gpt-5.4", api_key=None, base_url=None,
            credential_pool=CredentialPool("openai-codex", []),
            quiet_mode=True, skip_context_files=True, skip_memory=True,
            fallback_model=[{"provider": rung, "model": model, "api_key": key}],
        )

    assert (agent.provider, agent._fallback_activated) == (rung, True)
    assert (agent._anthropic_client is not None, agent.client is None) == (native_client, native_client)
    assert str(agent.base_url).rstrip("/") == base_url
    assert str(agent._primary_runtime["base_url"]).rstrip("/") == base_url
    assert getattr(agent._credential_pool, "provider", None) != "openai-codex"
    assert (agent._use_prompt_caching, agent._use_native_cache_layout) == (True, native_client)
    assert agent._primary_runtime["use_prompt_caching"] is True
    if native_client:
        assert agent._primary_runtime["anthropic_api_key"] == key


@pytest.mark.parametrize("rung, model, env_var", [
    ("anthropic", "claude-sonnet-4-5", "ANTHROPIC_API_KEY"),
    ("openrouter", "anthropic/claude-sonnet-4.5", "OPENROUTER_API_KEY"),
])
def test_init_fallback_rung_keeps_its_explicit_key_and_own_timeout(tmp_path, monkeypatch, rung, model, env_var):
    """The rung's client takes the rung's configured timeout, not the dead primary's, and a pool
    that does not hold the rung's explicit key is not bound: the next turn's restore would
    otherwise reselect from it and swap the configured key for the env-seeded one."""
    from agent import anthropic_adapter
    from agent.agent_runtime_helpers import restore_primary_runtime
    from agent.credential_pool import CredentialPool
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text(
        "providers:\n  openai-codex:\n    request_timeout_seconds: 7\n"
        f"  {rung}:\n    request_timeout_seconds: 300\n", encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(env_var, f"sk-{rung}-pool-key-" + "0" * 24)
    explicit = f"sk-{rung}-explicit-key-" + "1" * 24

    with patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs()), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch.object(anthropic_adapter, "build_anthropic_client",
                      wraps=anthropic_adapter.build_anthropic_client) as build:
        agent = AIAgent(
            provider="openai-codex", model="gpt-5.4", api_key=None, base_url=None,
            credential_pool=CredentialPool("openai-codex", []),
            quiet_mode=True, skip_context_files=True, skip_memory=True,
            fallback_model=[{"provider": rung, "model": model, "api_key": explicit}],
        )
        timeout = build.call_args.kwargs["timeout"] if agent._anthropic_client is not None \
            else agent._client_kwargs["timeout"]
        assert timeout == 300
        assert agent._credential_pool is None
        assert restore_primary_runtime(agent) is True
    assert (agent.provider, agent.api_key) == (rung, explicit)


@pytest.mark.parametrize("key, kept, remedy", [
    ("sk-pooled-" + "2" * 24, True, None),
    ("sk-explicit-" + "3" * 24, False, "hermes auth add anthropic --type api-key"),
    (lambda: "sk-minted-" + "4" * 24, False, "per-request token"),
])
def test_bind_init_fallback_runtime_keeps_only_a_pool_that_holds_the_key(caplog, key, kept, remedy):
    """A pool holding the rung's key as one of its entries stays bound and rotates; otherwise (an
    explicit key outside it, a per-request token callable) it is left unbound so restore cannot
    swap the credential."""
    from types import SimpleNamespace
    from agent.agent_init_fallback import bind_init_fallback_runtime
    from agent.credential_pool import CredentialPool, PooledCredential
    pool = CredentialPool("anthropic", [PooledCredential(
        provider="anthropic", id="row-1", label="row-1", auth_type="api_key", priority=0,
        source="manual", access_token="sk-pooled-" + "2" * 24)])
    agent = SimpleNamespace(provider="anthropic", model="claude-sonnet-4-5", base_url="https://api.anthropic.com",
                            api_key=key, _credential_pool=pool, _credential_pool_entry_id=None,
                            _anthropic_prompt_cache_policy=lambda: (True, True))
    with caplog.at_level("WARNING", logger="run_agent"):
        bind_init_fallback_runtime(agent)
    assert (agent._credential_pool is pool) is kept
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert [m for m in warnings if remedy and remedy in m] if remedy else not warnings
