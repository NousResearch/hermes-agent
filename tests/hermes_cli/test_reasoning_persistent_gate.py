"""``persistent`` is offered/accepted only on GPT-6.3 Astra routes (CLI, picker, gateway, TUI)."""
from types import SimpleNamespace

import pytest

from hermes_cli import reasoning_persistent as rp


@pytest.fixture(autouse=True)
def _no_catalog(monkeypatch):
    # No account catalog read: the static route check alone decides.
    import agent.codex_service_tiers as tiers
    monkeypatch.setattr(tiers, "codex_account_offers_persistent", lambda *a, **k: None)


@pytest.mark.parametrize("provider,model,base_url,api_mode,ok", [
    ("openai-codex", "gpt-6.3-astra", None, None, True),
    ("openai-codex", "gpt-6.3-astra", None, "codex_app_server", True),
    ("openai-codex", "gpt-6.3-astra", None, "auto", True),  # a runtime word, not an api_mode
    ("openai", "gpt-6.3-astra", "https://api.openai.com/v1", "codex_responses", True),
    ("openai-codex", "gpt-6.3-astra", None, "chat_completions", False),
    ("openai-codex", "gpt-6.2", None, None, False),
    ("openrouter", "openai/gpt-6.3-astra", "https://openrouter.ai/api/v1", None, False),
    ("anthropic", "claude-opus-5-5", None, None, False),
    (None, None, None, None, False),
])
def test_persistent_available(provider, model, base_url, api_mode, ok):
    assert rp.persistent_available(provider, model, base_url, api_mode) is ok
    levels = rp.filter_persistent(("high", "persistent"), provider, model, base_url, api_mode)
    assert ("persistent" in levels) is ok
    assert (rp.persistent_rejection("persistent", provider, model, base_url, api_mode) is None) is ok


def test_catalog_exclusion_hides_persistent(monkeypatch):
    import agent.codex_service_tiers as tiers
    monkeypatch.setattr(tiers, "codex_account_offers_persistent", lambda *a, **k: False)
    assert not rp.persistent_available("openai-codex", "gpt-6.3-astra")


def test_other_levels_never_refused():
    assert rp.persistent_rejection("high", "anthropic", "claude-opus-5-5") is None


def test_picker_rows_follow_the_pick():
    from hermes_cli.cli_model_switch_mixin import _picker_reasoning_rows
    astra = SimpleNamespace(target_provider="openai-codex", new_model="gpt-6.3-astra", base_url="", api_mode="")
    other = SimpleNamespace(target_provider="anthropic", new_model="claude-opus-5-5", base_url="", api_mode="")
    assert "persistent" in [v for v, _ in _picker_reasoning_rows(astra)]
    assert "persistent" not in [v for v, _ in _picker_reasoning_rows(other)]
    assert "persistent" not in [v for v, _ in _picker_reasoning_rows()]


def test_setup_main_model_levels():
    from hermes_cli.main_provider_setup import _main_model_reasoning_efforts
    levels = _main_model_reasoning_efforts("claude-opus-5-5", "anthropic") or []
    assert "persistent" not in levels


def test_gateway_apply_reasoning_refuses_persistent_off_astra(monkeypatch):
    import gateway.slash_commands_model as mod
    cls = next(v for v in vars(mod).values()
               if isinstance(v, type) and "_apply_reasoning_selection" in vars(v))
    runner = cls.__new__(cls)
    route = {"r": ("anthropic", "claude-opus-5-5", "auto", None)}
    monkeypatch.setattr(cls, "_reasoning_route", lambda self, key: route["r"], raising=False)
    import gateway.session_setting_commands as ssc
    monkeypatch.setattr(ssc, "local_live_for_route", lambda *a, **k: None)
    pins = []
    runner._set_session_reasoning_override = lambda key, v: pins.append(v)
    runner._evict_cached_agent = lambda key: None
    assert "persistent" not in runner._apply_reasoning_selection("k", "telegram", "persistant")
    reply = runner._apply_reasoning_selection("k", "telegram", "persistent")
    assert "GPT-6.3 Astra" in reply and pins == []
    route["r"] = ("openai-codex", "gpt-6.3-astra", "auto", None)
    assert "persistent" in runner._apply_reasoning_selection("k", "telegram", "persistant")
    assert pins == []
    runner._apply_reasoning_selection("k", "telegram", "persistent")
    assert pins == [{"enabled": True, "effort": "persistent"}]
