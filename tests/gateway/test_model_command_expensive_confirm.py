"""Gateway typed ``/model <name>`` must route through the expensive-model
confirmation gate.

The pickers (Telegram/Discord inline keyboards, TUI, dashboard) confirm
expensive models via their own UI affordances; the typed text command
previously bypassed the guard entirely — a user typing
``/model openai/gpt-5.5-pro`` switched silently while the picker warned.
These tests pin the typed path:

- warning fires → handler returns the slash-confirm prompt, switch NOT applied
- confirm ("once") → switch applies (session override set)
- cancel → switch not applied, current model unchanged
- no warning (cheap model) → switch applies immediately, no prompt
"""

from types import SimpleNamespace

import pytest
import hermes_yaml as yaml

from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource


def _make_runner():
    runner = object.__new__(GatewayRunner)
    runner.adapters = {}
    runner._voice_mode = {}
    runner._session_model_overrides = {}
    runner._running_agents = {}
    return runner


def _make_event(text):
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="12345", chat_type="dm"),
    )


def _fake_switch_result():
    from hermes_cli.model_switch import ModelSwitchResult

    return ModelSwitchResult(
        success=True,
        new_model="openai/gpt-5.5-pro",
        target_provider="openrouter",
        provider_changed=False,
        api_key="sk-test",
        base_url="https://openrouter.ai/api/v1",
        api_mode="chat_completions",
        provider_label="OpenRouter",
    )


def _fake_warning():
    return SimpleNamespace(
        message=(
            "!!! EXPENSIVE MODEL WARNING !!!\n"
            "openai/gpt-5.5-pro has known pricing above Hermes' safety threshold.\n"
            "did you mean to select openai/gpt-5.5?"
        ),
    )


def _setup_isolated_home(tmp_path, monkeypatch, *, warn):
    import gateway.run as gateway_run

    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    cfg_path = hermes_home / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"model": {"default": "old-model", "provider": "openrouter"}, "providers": {}}),
        encoding="utf-8",
    )

    monkeypatch.setattr(gateway_run, "_hermes_home", hermes_home)
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr("agent.model_metadata.fetch_model_metadata", lambda **kwargs: {})
    monkeypatch.setattr(
        "hermes_cli.model_switch.switch_model",
        lambda **kw: _fake_switch_result(),
    )
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: hermes_home)
    monkeypatch.setattr("hermes_cli.config.get_hermes_home", lambda: hermes_home)
    monkeypatch.setattr(
        "hermes_cli.model_cost_guard.expensive_model_warning",
        (lambda *a, **kw: _fake_warning()) if warn else (lambda *a, **kw: None),
    )
    return cfg_path


@pytest.mark.asyncio
async def test_typed_model_expensive_confirm_once_applies_switch(tmp_path, monkeypatch):
    """Resolving the confirm with "once" applies the switch."""
    _setup_isolated_home(tmp_path, monkeypatch, warn=True)
    runner = _make_runner()
    runner._evict_cached_agent = lambda session_key: None

    captured = {}

    async def _fake_request_slash_confirm(**kwargs):
        captured.update(kwargs)

    runner._request_slash_confirm = _fake_request_slash_confirm

    await runner._handle_model_command(_make_event("/model openai/gpt-5.5-pro"))
    assert runner._session_model_overrides == {}

    reply = await captured["handler"]("once")

    assert "gpt-5.5-pro" in reply
    overrides = list(runner._session_model_overrides.values())
    assert len(overrides) == 1
    assert overrides[0]["model"] == "openai/gpt-5.5-pro"


@pytest.mark.asyncio
async def test_failed_inplace_swap_aborts_commit(tmp_path, monkeypatch):
    """A failed in-place agent swap must be a no-op, not a dead session.

    Regression for #50163: the resolution pipeline succeeds (valid model name)
    but the cached agent's ``switch_model()`` raises mid-conversation (bad key /
    unreachable URL). The agent rolls itself back to the old working model; the
    gateway must NOT then commit the broken model as a session override or evict
    the working cached agent — otherwise the next message rebuilds a dead agent
    and the conversation is lost.
    """
    _setup_isolated_home(tmp_path, monkeypatch, warn=False)
    runner = _make_runner()

    # Working cached agent whose in-place swap fails (and rolls itself back).
    class _FailingAgent:
        def __init__(self):
            self.model = "old-model"
            self.provider = "openrouter"

        def switch_model(self, **kwargs):
            # Mirrors agent_runtime_helpers.switch_model: the real method
            # restores old state then re-raises. We keep model unchanged.
            raise RuntimeError("connection refused: bad base_url")

    import threading

    agent = _FailingAgent()
    runner._agent_cache = {}
    runner._agent_cache_lock = threading.Lock()
    session_key = runner._session_key_for_source(_make_event("/model x").source)
    runner._agent_cache[session_key] = [agent, None]
    runner._session_db = None

    evicted = []
    runner._evict_cached_agent = lambda sk: evicted.append(sk)

    result = await runner._handle_model_command(_make_event("/model openai/gpt-5.5-pro"))

    # Error surfaced to the user, not a success confirmation.
    assert result is not None
    assert "failed" in result.lower()
    # The broken switch must NOT have been committed anywhere.
    assert runner._session_model_overrides == {}
    # The working cached agent must NOT have been evicted.
    assert evicted == []


_PROVIDER_WARNING = (
    "PROVIDER AUTOMATICALLY CHANGED: openai-codex -> openrouter. "
    "No --provider argument was supplied. This change may incur additional costs."
)


def _provider_change_setup(tmp_path, monkeypatch, *, warn):
    """A resolved implicit switch that moved providers, applied to a cached live agent."""
    _setup_isolated_home(tmp_path, monkeypatch, warn=warn)
    runner = _make_runner()
    result = _fake_switch_result()
    result.provider_changed = True
    result.provider_switch_warning = _PROVIDER_WARNING
    result.warning_message = "Ordinary validation warning."
    monkeypatch.setattr("hermes_cli.model_switch.switch_model", lambda **kw: result)

    class _Agent:
        model = "old-model"
        provider = "openai-codex"
        fail = False

        def switch_model(self, **kwargs):
            if self.fail:
                raise RuntimeError("offline swap failure")
            self.model, self.provider = kwargs["new_model"], kwargs["new_provider"]

    agent = _Agent()
    runner._cached_agent_for = lambda session_key: agent
    evicted = []
    runner._evict_cached_agent = evicted.append
    return runner, agent, result, evicted


@pytest.mark.asyncio
async def test_provider_warning_waits_for_confirmation_then_leads_applied_reply(tmp_path, monkeypatch):
    runner, agent, result, _ = _provider_change_setup(tmp_path, monkeypatch, warn=True)
    captured = {}

    async def _fake_request_slash_confirm(**kwargs):
        captured.update(kwargs)
        return kwargs["message"]

    runner._request_slash_confirm = _fake_request_slash_confirm
    pending = await runner._handle_model_command(_make_event("/model openai/gpt-5.5-pro --session"))

    assert _PROVIDER_WARNING not in pending
    assert agent.model == "old-model"
    reply = await captured["handler"]("once")

    assert reply.startswith(f"🚨 **{_PROVIDER_WARNING}**\n")
    assert reply.index(_PROVIDER_WARNING) < reply.index("gpt-5.5-pro")
    assert result.warning_message in reply
    assert agent.model == result.new_model


@pytest.mark.asyncio
async def test_cancelled_confirmation_has_no_provider_warning(tmp_path, monkeypatch):
    runner, agent, _, evicted = _provider_change_setup(tmp_path, monkeypatch, warn=True)
    captured = {}

    async def _fake_request_slash_confirm(**kwargs):
        captured.update(kwargs)
        return kwargs["message"]

    runner._request_slash_confirm = _fake_request_slash_confirm
    pending = await runner._handle_model_command(_make_event("/model openai/gpt-5.5-pro --session"))
    reply = await captured["handler"]("cancel")

    assert _PROVIDER_WARNING not in pending + reply
    assert agent.model == "old-model"
    assert runner._session_model_overrides == {}
    assert evicted == []


@pytest.mark.asyncio
async def test_failed_cached_swap_has_no_provider_warning(tmp_path, monkeypatch):
    runner, agent, _, evicted = _provider_change_setup(tmp_path, monkeypatch, warn=False)
    agent.fail = True

    reply = await runner._handle_model_command(_make_event("/model openai/gpt-5.5-pro --session"))

    assert "failed" in reply.lower()
    assert _PROVIDER_WARNING not in reply
    assert agent.model == "old-model"
    assert runner._session_model_overrides == {}
    assert evicted == []


@pytest.mark.asyncio
async def test_immediately_applied_switch_leads_with_provider_warning(tmp_path, monkeypatch):
    runner, agent, result, _ = _provider_change_setup(tmp_path, monkeypatch, warn=False)

    async def _no_confirm(**kwargs):
        raise AssertionError("the provider warning adds no confirmation gate")

    runner._request_slash_confirm = _no_confirm
    reply = await runner._handle_model_command(_make_event("/model openai/gpt-5.5-pro --session"))

    assert reply.startswith(f"🚨 **{_PROVIDER_WARNING}**\n")
    assert result.warning_message in reply
    assert agent.model == result.new_model


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["auto", None], ids=["auto", "unset"])
async def test_uncached_local_endpoint_warns_on_implicit_cloud_switch(tmp_path, monkeypatch, provider):
    from hermes_cli import auth, runtime_provider

    _setup_isolated_home(tmp_path, monkeypatch, warn=False)
    # Unlike a loopback URL, a LAN endpoint is only recognized by the runtime bypass.
    model = {"default": "old-model", "base_url": "http://ollama.lan.invalid:11434/v1"}
    if provider:
        model["provider"] = provider
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda *a, **k: {"model": model})
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"model": model})
    monkeypatch.setattr("hermes_cli.left_core_migration.recover_for_provider", lambda name: None)
    monkeypatch.setattr(auth, "_openrouter_auto_detected", lambda reader: True)
    assert runtime_provider.resolve_runtime_provider()["provider"] == "custom"
    runner = _make_runner()
    monkeypatch.setattr(runner, "_evict_cached_agent", lambda key: None)

    reply = await runner._handle_model_command(_make_event("/model openai/gpt-5.5-pro --session"))

    assert next(iter(runner._session_model_overrides.values()))["provider"] == "openrouter"
    assert reply is not None
    assert "PROVIDER AUTOMATICALLY CHANGED: custom -> openrouter." in reply


@pytest.mark.asyncio
@pytest.mark.parametrize("configured_provider", ["auto", None], ids=["auto", "unset"])
@pytest.mark.parametrize("runtime_provider,target_provider", [
    ("openrouter", "openrouter"),
    ("openrouter", "anthropic"),
    ("anthropic", "openrouter"),
    ("anthropic", "anthropic"),
], ids=["openrouter-same", "openrouter-changed", "anthropic-changed", "anthropic-same"])
@pytest.mark.parametrize("cached", [True, False], ids=["cached", "cold"])
async def test_auto_provider_warning_uses_previous_runtime_without_changing_routing(
        tmp_path, monkeypatch, configured_provider, runtime_provider, target_provider, cached):
    """The real shared resolver must not compare the target with auto or its openrouter default."""
    from unittest.mock import AsyncMock

    from hermes_cli import model_switch as ms
    from hermes_cli.model_switch_provider_warning import implicit_provider_change_warning

    real_switch = ms.switch_model
    cfg_path = _setup_isolated_home(tmp_path, monkeypatch, warn=False)
    config = {
        "model": {"default": "old-model", **({"provider": configured_provider} if configured_provider else {})},
        "model_aliases": {"chosen-model": {"model": "next-model", "provider": target_provider}},
    }
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda *a, **k: config)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: config)
    monkeypatch.setattr(ms, "DIRECT_ALIASES", {})
    monkeypatch.setattr(ms, "_DIRECT_ALIAS_LOADED", None)
    monkeypatch.setattr(ms, "list_provider_models", lambda *a, **k: [])
    monkeypatch.setattr(ms, "get_model_capabilities", lambda *a, **k: None)
    monkeypatch.setattr(ms, "get_model_info", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", lambda **k: {
        "provider": target_provider, "api_key": "test-key", "base_url": "https://example.invalid/v1",
        "api_mode": "chat_completions",
    })
    monkeypatch.setattr("hermes_cli.runtime_provider._get_named_custom_provider", lambda p: None)
    monkeypatch.setattr("hermes_cli.models_validate.validate_requested_model", lambda *a, **k: {
        "accepted": True, "recognized": True, "message": "Ordinary validation warning.",
    })
    monkeypatch.setattr("agent.compaction.modes.native.resolve_native_compaction_capabilities", lambda **k: {})
    routed_from = []

    def resolve(**kwargs):
        routed_from.append(kwargs["current_provider"])
        return real_switch(**kwargs)

    monkeypatch.setattr(ms, "switch_model", resolve)
    runner = _make_runner()
    agent = SimpleNamespace(provider=runtime_provider, model="old-model")
    agent.switch_model = lambda **kwargs: setattr(agent, "provider", kwargs["new_provider"])
    monkeypatch.setattr(runner, "_cached_agent_for", lambda key: agent if cached else None)
    monkeypatch.setattr(runner, "_evict_cached_agent", lambda key: None)
    # The existing read-only detector supplies the effective provider when no agent is cached.
    detect_provider = AsyncMock(return_value=runtime_provider)
    monkeypatch.setattr(runner, "_resolve_display_provider", detect_provider)

    reply = await runner._handle_model_command(_make_event("/model chosen-model --session"))

    assert reply is not None
    assert routed_from == [configured_provider or "openrouter"]
    assert next(iter(runner._session_model_overrides.values()))["provider"] == target_provider
    expected = implicit_provider_change_warning(runtime_provider, target_provider)
    if expected:
        assert reply.startswith(f"🚨 **{expected}**\n"), reply
        assert reply.count("PROVIDER AUTOMATICALLY CHANGED") == 1
    else:
        assert "PROVIDER AUTOMATICALLY CHANGED" not in reply
    assert "Ordinary validation warning." in reply
    if cached:
        detect_provider.assert_not_awaited()
    else:
        detect_provider.assert_awaited_once_with(cfg_path.parent)
