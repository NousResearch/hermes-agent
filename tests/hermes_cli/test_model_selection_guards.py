"""Tests for the unified model-selection guard registry."""

from unittest.mock import patch

from agent.i18n import t
from agent.models_dev import ModelInfo
from hermes_cli.model_selection_guards import (
    SelectionContext,
    SelectionWarning,
    combined_selection_warning,
    selection_warnings,
)


def test_large_switch_renders_in_session_language(hermes_home, monkeypatch):
    monkeypatch.delenv("HERMES_LANGUAGE", raising=False)
    hermes_home.write_config({
        "display": {"language": "zh-CN"},
        "model": {"switch_context_confirm_tokens": 120_000},
    })
    warning = combined_selection_warning(
        "auto/kimi-k3.1-pro", selection_context=SelectionContext(357_881, "old")
    )
    assert warning is not None
    prompt = t("gateway.model.guard_confirm", title=warning.title, message=warning.message, prefix="/")
    assert "长上下文模型切换警告" in prompt
    assert "357,881" in prompt and "切换到 auto/kimi-k3.1-pro" in prompt
    assert "model.switch_context_confirm_tokens" in prompt and "120,000" in prompt
    assert "/approve" in prompt and "/cancel" in prompt


def test_combined_cost_and_data_warnings_follow_language_changes(monkeypatch):
    model = "meta/muse-spark-contributor"
    info = ModelInfo(
        id=model, name=model, family="", provider_id="openrouter",
        cost_input=50.0, cost_output=200.0,
    )
    monkeypatch.setenv("HERMES_LANGUAGE", "zh-CN")
    warning = combined_selection_warning(model, provider="openrouter", model_info=info)
    assert warning is not None and warning.kind == "multiple"
    assert "模型选择警告" in warning.title
    assert "输入" in warning.message and "$50.00/M" in warning.message
    assert "价格来源" in warning.message and "models.dev" in warning.message
    assert "训练" in warning.message and "-contributor" in warning.message

    monkeypatch.setenv("HERMES_LANGUAGE", "en")
    english = combined_selection_warning(model, provider="openrouter", model_info=info)
    assert english is not None and english.title == "Model Selection Warning"
    assert "Input tokens: $50.00/M" in english.message
    assert "train future Meta models" in english.message


def test_no_guard_fires_on_ordinary_model():
    # No pricing data (no provider), no data-policy rule match.
    assert selection_warnings("some/ordinary-model") == []
    assert combined_selection_warning("some/ordinary-model") is None


def test_data_policy_guard_fires_through_registry():
    warnings = selection_warnings("muse-spark-1.2-contributor", provider="custom")
    kinds = [w.kind for w in warnings]
    assert "data_policy" in kinds
    w = next(w for w in warnings if w.kind == "data_policy")
    assert "train" in w.message.lower()


def test_include_kinds_filters_guards():
    warnings = selection_warnings(
        "muse-spark-1.2-contributor",
        provider="custom",
        include_kinds=["cost"],
    )
    assert all(w.kind == "cost" for w in warnings)
    assert not any(w.kind == "data_policy" for w in warnings)


def test_combined_selection_warning_single():
    w = combined_selection_warning("muse-spark-1.2-contributor")
    assert w is not None
    assert w.kind == "data_policy"


def test_combined_selection_warning_merges_multiple():
    cost = SelectionWarning(
        kind="cost",
        title="Expensive Model Warning",
        model="m",
        provider="p",
        message="COST BLOCK",
    )
    policy = SelectionWarning(
        kind="data_policy",
        title="Data-Training Tier Warning",
        model="m",
        provider="p",
        message="POLICY BLOCK",
    )
    with patch(
        "hermes_cli.model_selection_guards._GUARDS",
        (lambda *a: cost, lambda *a: policy),
    ):
        merged = combined_selection_warning("m")
    assert merged is not None
    assert merged.kind == "multiple"
    assert "COST BLOCK" in merged.message
    assert "POLICY BLOCK" in merged.message


def test_misbehaving_guard_never_breaks_selection():
    def _boom(*args):
        raise RuntimeError("bad guard")

    with patch(
        "hermes_cli.model_selection_guards._GUARDS",
        (_boom,),
    ):
        assert selection_warnings("anything") == []


def test_cost_guard_still_fires_through_registry():
    # The registry must preserve the existing cost-guard behavior; feed it
    # explicit model_info so no network lookup is needed.
    info = ModelInfo(
        id="pricey/model",
        name="pricey/model",
        family="",
        provider_id="anthropic",
        cost_input=50.0,
        cost_output=200.0,
    )
    warnings = selection_warnings(
        "pricey/model", provider="anthropic", model_info=info
    )
    assert any(w.kind == "cost" for w in warnings)
