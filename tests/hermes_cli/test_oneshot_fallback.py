"""#81209: ``hermes -z`` must consult the fallback chain at *resolution* time.

A quota-exhausted / expired primary raises ``AuthError`` from ``resolve_runtime_provider`` before
``AIAgent`` exists, so the mid-session ``fallback_model`` wiring never gets a chance. The shared
``resolve_runtime_with_fallback`` helper gives oneshot the gateway's resolution-time behaviour."""

import pytest

from hermes_cli.auth import AuthError
from hermes_cli.runtime_provider import resolve_runtime_with_fallback

_CFG = {"fallback_providers": [
    {"provider": "anthropic", "model": "claude-x", "api_key": "fb-key"},
    {"provider": "openai", "model": "gpt-x"},
]}


class TestResolveRuntimeWithFallback:
    def test_auth_error_walks_chain_in_order_and_re_raises_primary(self, monkeypatch):
        calls = []

        def fake_resolve(**kw):
            calls.append(kw)
            if kw.get("requested") == "openai-codex":
                raise AuthError("Codex provider quota exhausted (429); retry after 39750s.")
            if kw.get("requested") == "anthropic":
                raise AuthError("anthropic key missing")
            return {"provider": kw["requested"], "api_key": "backup-key"}

        monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", fake_resolve)
        runtime, entry = resolve_runtime_with_fallback(_CFG, requested="openai-codex", target_model="gpt-5.4")
        assert (runtime["provider"], entry["model"]) == ("openai", "gpt-x")
        # Chain walked in config order; the first entry got its inline api_key and its own model.
        assert [c.get("requested") for c in calls] == ["openai-codex", "anthropic", "openai"]
        assert calls[1]["explicit_api_key"] == "fb-key" and calls[1]["target_model"] == "claude-x"

        def all_fail(**kw):
            raise AuthError("primary down" if kw.get("requested") == "openai-codex" else "fallback down")

        monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", all_fail)
        with pytest.raises(AuthError, match="primary down"):  # primary-error precedence
            resolve_runtime_with_fallback(_CFG, requested="openai-codex")

    def test_misconfiguration_is_never_rerouted(self, monkeypatch, caplog):
        def typo(**kw):
            raise ValueError("Unknown provider 'antropic'")

        monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", typo)
        with pytest.raises(ValueError):
            resolve_runtime_with_fallback(_CFG, requested="antropic")
        monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", lambda **kw: {"provider": "p"})
        assert resolve_runtime_with_fallback({}) == ({"provider": "p"}, None)

        # A misconfigured *fallback* entry is skipped, but loudly: a typo must not vanish at debug level.
        def primary_down_first_entry_typo(**kw):
            if kw.get("requested") == "openai-codex":
                raise AuthError("primary down")
            if kw.get("requested") == "anthropic":
                raise ValueError("Unknown provider")
            return {"provider": kw["requested"], "api_key": "backup-key"}

        monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", primary_down_first_entry_typo)
        with caplog.at_level("WARNING", logger="hermes_cli.runtime_provider"):
            _, entry = resolve_runtime_with_fallback(_CFG, requested="openai-codex")
        assert entry["provider"] == "openai"
        assert any(r.levelname == "WARNING" and "anthropic" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("field,policy", [({"service_tier_override": " NORMAL "}, "normal"),
                                          ({}, None), ({"service_tier_override": "unsupported-private-marker"}, None)])
def test_resolved_fallback_policy_is_validated_without_logging_the_bad_value(monkeypatch, caplog, field, policy):
    """The shared resolution-time walker (gateway, ``-z``, frozen session routes) carries the selected
    entry's tier policy with its credentials; an unsupported value is refused without echoing it."""
    from tests.agent.fallback_policy_wire import first_wire_from_runtime

    def resolve(**kwargs):
        if kwargs.get("requested") == "primary":
            raise AuthError("no key")
        return {"provider": "custom", "api_key": "fixture-key", "base_url": "https://fallback.example/v1"}

    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", resolve)
    cfg = {"fallback_providers": [{"provider": "custom", "model": "fallback", **field}]}
    with caplog.at_level("WARNING"):
        runtime, entry = resolve_runtime_with_fallback(cfg, requested="primary")
    assert entry is not None
    assert entry["model"] == "fallback"
    assert runtime.get("fallback_service_tier_override") == policy
    if field and policy is None:
        assert "Ignoring unsupported fallback service_tier_override" in caplog.text
        assert "unsupported-private-marker" not in caplog.text
    wire, snapshot = first_wire_from_runtime({**runtime, "model": entry["model"]})
    assert snapshot["fallback_service_tier_override"] == policy
    assert ("service_tier" in wire) is (policy is None)
    assert ("speed" in wire) is (policy is None)
    assert ("service_tier" in wire["extra_body"]) is (policy is None)


def test_resolution_validates_policy_before_reading_entry_credentials(monkeypatch, caplog):
    from hermes_cli import fallback_config

    def resolve(**kwargs):
        if kwargs.get("requested") == "primary":
            raise AuthError("no key")
        return {"provider": "custom", "api_key": "fixture-key", "base_url": "https://fixture.example.test/v1"}

    observed = []

    def read_key(entry):
        observed.append("Ignoring unsupported fallback service_tier_override" in caplog.text)

    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", resolve)
    monkeypatch.setattr(fallback_config, "resolve_entry_api_key", read_key)
    config = {"fallback_providers": [{"provider": "custom", "model": "backup",
                                      "service_tier_override": "bad-private-value"}]}
    runtime, _ = resolve_runtime_with_fallback(config, requested="primary")
    assert observed == [True]
    assert "bad-private-value" not in caplog.text
    assert runtime.get("fallback_service_tier_override") is None
