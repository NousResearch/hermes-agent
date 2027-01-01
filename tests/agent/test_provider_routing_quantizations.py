"""``provider_routing.quantizations``: the OpenRouter precision allowlist on the ``provider`` object."""
import logging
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
    def _set(routing):
        import hermes_cli.config as config_mod
        monkeypatch.setattr(config_mod, "load_config_readonly", lambda: {"provider_routing": routing})
    return _set


def test_flat_quantizations_are_forwarded(routing_cfg):
    routing_cfg({"sort": "price", "quantizations": ["fp8", "bf16"]})
    assert cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4-pro"))["quantizations"] == ["fp8", "bf16"]


def test_quantizations_are_normalized_and_deduplicated(routing_cfg):
    routing_cfg({"quantizations": [" FP8 ", "fp8", "Mxfp8", "fp4"]})
    assert cch._provider_preferences_for_agent(_agent("m"))["quantizations"] == ["fp8", "mxfp8", "fp4"]


def test_invalid_quantizations_are_dropped_with_a_warning(routing_cfg, caplog):
    routing_cfg({"quantizations": ["fp8", "f8", 8, "", "fp4"]})
    with caplog.at_level(logging.WARNING, logger="agent.chat_completion_helpers"):
        prefs = cch._provider_preferences_for_agent(_agent("m"))
    assert prefs["quantizations"] == ["fp8", "fp4"]
    assert "f8" in caplog.text


def test_all_invalid_quantizations_leave_the_key_omitted(routing_cfg):
    routing_cfg({"quantizations": ["f8", 8]})
    assert "quantizations" not in cch._provider_preferences_for_agent(_agent("m"))


def test_quantizations_absent_from_config_are_not_sent(routing_cfg):
    routing_cfg({"sort": "price"})
    assert "quantizations" not in cch._provider_preferences_for_agent(_agent("m"))


def test_per_model_quantizations_override_the_flat_list(routing_cfg):
    routing_cfg({"quantizations": ["fp8", "fp16"], "models": {
        "deepseek/deepseek-v4-pro": {"quantizations": ["bf16", "fp8"]},
        "deepseek/deepseek-v4-flash": {"sort": "throughput"},
    }})
    assert cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4-pro"))["quantizations"] == ["bf16", "fp8"]
    assert cch._provider_preferences_for_agent(_agent("deepseek/deepseek-v4-flash"))["quantizations"] == ["fp8", "fp16"]
    assert cch._provider_preferences_for_agent(_agent("other/model"))["quantizations"] == ["fp8", "fp16"]
