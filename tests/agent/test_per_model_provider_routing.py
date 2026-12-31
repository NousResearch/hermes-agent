"""``provider_routing`` — flat values, ``models.<id>`` overlays, and the ``zdr`` privacy pin.

``zdr`` is an OpenRouter provider-routing field (the request dies with ``404 All providers have been
ignored`` when no routed endpoint keeps zero retention). It reaches ``extra_body["provider"]``
through ``_provider_preferences_for_agent`` and the OpenRouter profile's ``build_extra_body``.
"""
from types import SimpleNamespace

import pytest

from agent import chat_completion_helpers as cch


def _agent(model, **flat):
    base = dict(providers_allowed=None, providers_ignored=None, providers_order=None, provider_sort="price",
                provider_require_parameters=False, provider_data_collection=None)
    base.update(flat)
    return SimpleNamespace(model=model, **base)


@pytest.fixture
def routing_cfg(monkeypatch):
    cfg = {"provider_routing": {"sort": "price", "models": {
        "openai/gpt-6-astra": {"only": ["openai"]},
        "anthropic/claude-fable-5.1": {"only": ["anthropic"], "sort": "throughput"},
    }}}
    import hermes_cli.config as config_mod
    monkeypatch.setattr(config_mod, "load_config_readonly", lambda: cfg)
    return cfg


@pytest.fixture
def set_cfg(monkeypatch):
    import hermes_cli.config as config_mod

    def _set(payload):
        monkeypatch.setattr(config_mod, "load_config_readonly", lambda: payload)

    return _set


def test_per_model_entry_overlays_flat_routing_for_that_model_only(routing_cfg):
    assert cch._provider_preferences_for_agent(_agent("openai/gpt-6-astra")) == {"only": ["openai"], "sort": "price"}
    # A per-model key wins over the flat one; unset keys fall through.
    assert cch._provider_preferences_for_agent(_agent("anthropic/claude-fable-5.1")) == {
        "only": ["anthropic"], "sort": "throughput"}
    # Unlisted model keeps the flat behaviour; no pin leaks across models.
    assert cch._provider_preferences_for_agent(_agent("moonshotai/kimi-k2.6")) == {"sort": "price"}


def test_per_model_match_is_spelling_tolerant_and_follows_model_switch(routing_cfg):
    agent = _agent("openrouter/openai/gpt-6-astra", providers_allowed=["together"])
    assert cch._provider_preferences_for_agent(agent)["only"] == ["openai"]
    agent.model = "claude-fable-5-1"
    assert cch._provider_preferences_for_agent(agent)["only"] == ["anthropic"]


def test_zdr_true_is_forwarded(set_cfg):
    set_cfg({"provider_routing": {"zdr": True}})
    prefs = cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4.1-flash-1017"))
    assert prefs["zdr"] is True
    assert prefs["sort"] == "price"


def test_zdr_absent_or_false_is_not_sent(set_cfg):
    set_cfg({"provider_routing": {"order": ["deepinfra"]}})
    assert "zdr" not in cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4.1-flash-1017"))

    set_cfg({"provider_routing": {"zdr": False}})
    assert "zdr" not in cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4.1-flash-1017"))

    set_cfg({})
    assert "zdr" not in cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4.1-flash-1017"))


def test_zdr_survives_a_non_dict_block(set_cfg):
    set_cfg({"provider_routing": None})
    assert "zdr" not in cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4.1-flash-1017"))


def test_zdr_per_model_only_enablement(set_cfg):
    """No flat ``zdr``: a ``models.<id>.zdr: true`` entry enables the pin for that model alone."""
    set_cfg({"provider_routing": {"models": {"deepseek/deepseek-v4.1-flash-1017": {"zdr": True}}}})
    assert cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4.1-flash-1017"))["zdr"] is True
    assert "zdr" not in cch._provider_preferences_for_agent(_agent("openai/gpt-6-astra"))


def test_zdr_is_overridable_per_model(set_cfg):
    set_cfg(
        {
            "provider_routing": {
                "zdr": True,
                "models": {"deepseek/deepseek-v4.1-flash-1017": {"zdr": False}},
            }
        }
    )
    assert "zdr" not in cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4.1-flash-1017"))
    # A model with no override keeps the flat pin.
    assert cch._provider_preferences_for_agent(_agent("openai/gpt-6-astra"))["zdr"] is True


def test_zdr_string_booleans_share_one_contract(set_cfg):
    """A quoted "false" is false — never truthy — on both the flat and the per-model path."""
    set_cfg({"provider_routing": {"zdr": "false"}})
    assert "zdr" not in cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4.1-flash-1017"))

    set_cfg({"provider_routing": {"zdr": "true"}})
    assert cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4.1-flash-1017"))["zdr"] is True

    set_cfg({"provider_routing": {"zdr": True, "models": {"deepseek/deepseek-v4.1-flash-1017": {"zdr": "false"}}}})
    assert "zdr" not in cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4.1-flash-1017"))


@pytest.mark.parametrize("bad", ["yes", "on", "", "1", 1, ["true"], {"enabled": True}])
def test_zdr_invalid_values_are_ignored_with_a_warning(set_cfg, caplog, bad):
    set_cfg({"provider_routing": {"zdr": bad}})
    with caplog.at_level("WARNING"):
        prefs = cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4.1-flash-1017"))
    assert "zdr" not in prefs
    assert any("invalid OpenRouter provider.zdr value" in rec.message for rec in caplog.records)


def test_zdr_config_read_failure_is_logged_not_silent(monkeypatch, caplog):
    """The privacy control never disappears quietly: a config read error logs a warning."""
    import hermes_cli.config as config_mod

    def _boom():
        raise RuntimeError("config store unavailable")

    monkeypatch.setattr(config_mod, "load_config_readonly", _boom)
    with caplog.at_level("WARNING"):
        prefs = cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4.1-flash-1017"))
    assert "zdr" not in prefs
    assert any("provider_routing not applied: configuration read failed" in rec.message for rec in caplog.records)


def test_provider_routing_config_is_read_once_per_call(monkeypatch):
    import hermes_cli.config as config_mod

    calls = []

    def _count():
        calls.append(1)
        return {"provider_routing": {"zdr": True}}

    monkeypatch.setattr(config_mod, "load_config_readonly", _count)
    assert cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4.1-flash-1017"))["zdr"] is True
    assert len(calls) == 1


def test_zdr_reaches_the_openrouter_provider_payload(set_cfg):
    """The registered-provider path carries the pin, and omits it when off."""
    from providers import get_provider_profile

    profile = get_provider_profile("openrouter")
    set_cfg({"provider_routing": {"zdr": True}})
    prefs = cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4.1-flash-1017"))
    body = profile.build_extra_body(model="deepseek/deepseek-v4.1-flash-1017", provider_preferences=prefs)
    assert body["provider"]["zdr"] is True

    set_cfg({"provider_routing": {"zdr": False}})
    prefs = cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4.1-flash-1017"))
    body = profile.build_extra_body(model="deepseek/deepseek-v4.1-flash-1017", provider_preferences=prefs)
    assert "provider" not in body or "zdr" not in body["provider"]
