"""Named custom routes use the same reasoning contract as bare custom.

Regression for https://github.com/NousResearch/hermes-agent/issues/119681
"""
from providers import get_provider_profile, register_provider
from providers.base import ProviderProfile
from agent.transports.chat_completions import ChatCompletionsTransport


def test_bare_named_custom_provider_gets_custom_profile(monkeypatch):
    """Bare name (no ``custom:`` prefix) configured in providers: resolves to custom profile.

    Regression for https://github.com/NousResearch/hermes-agent/issues/119681
    """
    import providers
    get_provider_profile("custom")
    monkeypatch.setattr(providers, "_REGISTRY", dict(providers._REGISTRY))
    monkeypatch.setattr(providers, "_ALIASES", dict(providers._ALIASES))
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    custom_profile = get_provider_profile("custom")
    assert custom_profile is not None

    def fake_has_named(name):
        return name == "my-endpoint"

    with monkeypatch.context() as m:
        m.setattr("hermes_cli.runtime_provider_custom.has_named_custom_provider", fake_has_named)
        result = get_provider_profile("my-endpoint")
    assert result is custom_profile


def test_named_custom_route_keeps_final_reasoning_effort():
    transport = ChatCompletionsTransport()
    for effort in ("low", "medium", "high"):
        outputs = [transport.build_kwargs(
            "fixture-model", [{"role": "user", "content": "fixture"}],
            provider_profile=get_provider_profile(provider),
            base_url="http://127.0.0.1:1/v1",
            reasoning_config={"enabled": True, "effort": effort},
        ) for provider in ("custom", "custom:fixture")]
        assert outputs[0]["reasoning_effort"] == effort
        assert outputs[1] == outputs[0]


def test_named_custom_fallback_does_not_override_registered_routes(monkeypatch):
    import providers
    get_provider_profile("custom")
    monkeypatch.setattr(providers, "_REGISTRY", dict(providers._REGISTRY))
    monkeypatch.setattr(providers, "_ALIASES", dict(providers._ALIASES))
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    dedicated = ProviderProfile(name="custom:fixture")
    register_provider(dedicated)
    assert get_provider_profile("custom:fixture") is dedicated
    assert get_provider_profile("CUSTOM:unregistered") is get_provider_profile("custom")
    assert get_provider_profile("NONEXISTENT") is None


def test_bare_named_custom_memo_caches_the_helper_result(monkeypatch):
    """The miss-path helper runs once per (home, name); repeats are memo hits.

    Uncached it walks the provider registry per call (~2.5ms; #120901 review),
    which lands inside per-model prefix loops.
    """
    import providers
    from hermes_constants import get_hermes_home, hermes_home_key

    home, hkey = get_hermes_home(), hermes_home_key()
    calls = []

    def fake(name):
        calls.append(name)
        return False

    with monkeypatch.context() as m:
        m.setattr("hermes_cli.runtime_provider_custom.has_named_custom_provider", fake)
        assert providers._has_named_custom_provider("zzz-unknown", home, hkey) is False
        assert providers._has_named_custom_provider("zzz-unknown", home, hkey) is False
    assert calls == ["zzz-unknown"], f"second lookup must be a memo hit, got calls={calls}"


def test_bare_named_custom_memo_invalidates_on_config_change(monkeypatch):
    """A config edit re-arms the memo: the signature is the same signal load_config uses."""
    import providers
    from hermes_constants import get_hermes_home, hermes_home_key

    home, hkey = get_hermes_home(), hermes_home_key()
    cfg = home / "config.yaml"

    # No config file: nothing configured.
    assert providers._has_named_custom_provider("my-endpoint", home, hkey) is False

    cfg.write_text("providers:\n  my-endpoint:\n    base_url: http://127.0.0.1:1/v1\n")
    assert providers._has_named_custom_provider("my-endpoint", home, hkey) is True

    cfg.write_text("{}\n")
    assert providers._has_named_custom_provider("my-endpoint", home, hkey) is False


def test_bare_named_custom_memo_is_keyed_by_home(monkeypatch):
    """Two home keys never borrow each other's answers (multiplex isolation)."""
    import providers
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    answers = {"key-a": True, "key-b": False}
    current = {"k": "key-a"}

    def fake(name):
        return answers[current["k"]]

    with monkeypatch.context() as m:
        m.setattr("hermes_cli.runtime_provider_custom.has_named_custom_provider", fake)
        assert providers._has_named_custom_provider("n", home, "key-a") is True
        current["k"] = "key-b"
        assert providers._has_named_custom_provider("n", home, "key-b") is False
        # key-a's slot still holds True — key-b's False never leaked into it.
        assert providers._has_named_custom_provider("n", home, "key-a") is True


# --- Route-aware resolution (agent.reasoning_carriers.resolve_agent_provider_profile) ---

def _isolate_registry(monkeypatch):
    import providers
    get_provider_profile("custom")
    monkeypatch.setattr(providers, "_REGISTRY", dict(providers._REGISTRY))
    monkeypatch.setattr(providers, "_ALIASES", dict(providers._ALIASES))
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    monkeypatch.setattr(providers, "_NAMED_CUSTOM_MEMO", {})
    monkeypatch.setattr(providers, "_NAMED_CUSTOM_MEMO_SIG", {})


class _RelayProfile(ProviderProfile):
    """A dedicated named-custom profile carrying a request-time quirk the generic billing-class profile lacks."""

    def build_api_kwargs_extras(self, *, reasoning_config=None, ollama_num_ctx=None, **context):
        return {"relay_lane": "dedicated"}, {}


def test_named_custom_runtime_resolves_its_dedicated_profile(monkeypatch):
    """provider='custom' + requested_provider='<slug>' → the dedicated custom:<slug> profile wins."""
    from types import SimpleNamespace

    from agent.reasoning_carriers import resolve_agent_provider_profile

    _isolate_registry(monkeypatch)
    dedicated = _RelayProfile(name="custom:acme-relay")
    register_provider(dedicated)
    agent = SimpleNamespace(provider="custom", requested_provider="acme-relay")
    assert resolve_agent_provider_profile(agent) is dedicated


def test_named_custom_resolution_is_route_aware_not_class_named(monkeypatch):
    """A registered non-custom runtime keeps its own profile even with a stale requested slug.

    The route gate is registry identity against the bare ``custom`` billing class,
    so an absent profile on a non-custom runtime can never consult the fallback.
    """
    from types import SimpleNamespace

    from agent.reasoning_carriers import resolve_agent_provider_profile

    _isolate_registry(monkeypatch)
    own = _RelayProfile(name="own-relay")
    register_provider(own)
    register_provider(ProviderProfile(name="custom:acme-relay"))
    agent = SimpleNamespace(provider="own-relay", requested_provider="acme-relay")
    assert resolve_agent_provider_profile(agent) is own


def test_yaml_only_named_custom_keeps_the_generic_profile(monkeypatch):
    """A configured-but-unregistered slug (YAML-only) stays on the generic custom profile.

    The chat_wire_messages lookup (dispatch and projection share it) resolves the
    same profile, so a YAML-only name behaves exactly as before this resolver.
    """
    from types import SimpleNamespace

    from agent.reasoning_carriers import chat_wire_messages, resolve_agent_provider_profile

    _isolate_registry(monkeypatch)
    generic = get_provider_profile("custom")
    with monkeypatch.context() as m:
        m.setattr("hermes_cli.runtime_provider_custom.has_named_custom_provider",
                  lambda name: name == "yaml-only-relay")
        agent = SimpleNamespace(provider="custom", requested_provider="yaml-only-relay",
                                model="relay-model", base_url="https://yaml-only-relay.example/v1")
        assert resolve_agent_provider_profile(agent) is generic
        profile, rows = chat_wire_messages(agent, [{"role": "user", "content": "fixture"}])
    assert profile is generic
    assert rows[0]["role"] == "user"


def test_alias_collision_resolves_through_the_registry(monkeypatch):
    """The requested slug is looked up as a registry name, aliases included."""
    import providers
    from types import SimpleNamespace

    from agent.reasoning_carriers import resolve_agent_provider_profile

    _isolate_registry(monkeypatch)
    dedicated = _RelayProfile(name="acme-llm")
    register_provider(dedicated)
    providers._ALIASES["relay-alias"] = "acme-llm"
    agent = SimpleNamespace(provider="custom", requested_provider="relay-alias")
    assert resolve_agent_provider_profile(agent) is dedicated


def test_custom_requested_slug_and_missing_slug_keep_the_generic_profile(monkeypatch):
    """requested_provider='custom' itself, and an absent slug, never trigger the fallback."""
    from types import SimpleNamespace

    from agent.reasoning_carriers import resolve_agent_provider_profile

    _isolate_registry(monkeypatch)
    generic = get_provider_profile("custom")
    assert resolve_agent_provider_profile(
        SimpleNamespace(provider="custom", requested_provider="custom")) is generic
    assert resolve_agent_provider_profile(
        SimpleNamespace(provider="custom", requested_provider="")) is generic
    assert resolve_agent_provider_profile(SimpleNamespace(provider="custom")) is generic


def test_dedicated_profile_quirks_reach_the_outgoing_kwargs(monkeypatch):
    """Wire-level capture of the outgoing request body, sanitized.

    The resolved dedicated profile's extras land in the request the transport
    would send; the generic billing-class profile's Ollama-only ``think`` flag
    never reaches a non-Ollama endpoint's wire, and its reasoning_effort does.
    """
    from types import SimpleNamespace

    from agent.reasoning_carriers import resolve_agent_provider_profile
    from agent.transports.chat_completions import ChatCompletionsTransport

    _isolate_registry(monkeypatch)
    dedicated = _RelayProfile(name="custom:acme-relay")
    register_provider(dedicated)
    agent = SimpleNamespace(provider="custom", requested_provider="acme-relay")
    profile = resolve_agent_provider_profile(agent)

    transport = ChatCompletionsTransport()
    messages = [{"role": "user", "content": "fixture"}]
    dedicated_kwargs = transport.build_kwargs(
        "relay-model", list(messages), provider_profile=profile,
        base_url="https://acme-relay.example/v1",
        reasoning_config={"enabled": True, "effort": "medium"})
    assert dedicated_kwargs["extra_body"]["relay_lane"] == "dedicated"

    generic_kwargs = transport.build_kwargs(
        "relay-model", list(messages), provider_profile=get_provider_profile("custom"),
        base_url="https://acme-relay.example/v1",
        reasoning_config={"enabled": True, "effort": "medium"})
    assert "think" not in (generic_kwargs.get("extra_body") or {})
    assert "relay_lane" not in (generic_kwargs.get("extra_body") or {})
    assert generic_kwargs.get("reasoning_effort") == "medium"


def test_output_reservation_uses_the_same_route_aware_profile(monkeypatch):
    """The compaction cap reads the same resolved profile the dispatch path uses."""
    from types import SimpleNamespace

    from agent.compaction import output_reservation
    from agent import request_compat
    from agent.reasoning_carriers import resolve_agent_provider_profile

    _isolate_registry(monkeypatch)
    dedicated = _RelayProfile(name="custom:acme-relay")
    register_provider(dedicated)
    agent = SimpleNamespace(provider="custom", requested_provider="acme-relay",
                            model="relay-model", max_tokens=None,
                            _max_tokens_param=lambda: None, api_mode="chat_completions",
                            request_overrides=None)

    seen = {}
    original_inputs = request_compat.request_compat_inputs

    def spy_inputs(agent, profile=None):
        seen["profile"] = profile
        return original_inputs(agent, profile=profile)

    monkeypatch.setattr(request_compat, "request_compat_inputs", spy_inputs)
    output_reservation._chat_completions_sent_cap(agent)
    assert seen["profile"] is dedicated
