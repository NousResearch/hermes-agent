"""A benched primary stays benched across gateway turns (#167360).

Evicting the agent that holds the primary's cooldown, re-resolving the pool without the model, or
pinning the session's route to the fallback all made every later message retry the benched
primary (another 429, another fallback notice, a cold prompt cache)."""
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import hermes_time
import pytest

from gateway.run_turn import GatewayTurnMixin
from gateway.run_turn_prepare import GatewayTurnPrepareMixin
from gateway.session import Platform, SessionSource
from gateway.turn_context import TurnContext
from hermes_cli.auth import AuthError
from tests.gateway.test_pre_agent_fallback_notice import _RecordingAgent, _runner_with_real_runtime_resolution

PRIMARY = {"provider": "anthropic", "model": "claude-opus-4-6", "base_url": "https://api.anthropic.com",
           "api_mode": "anthropic_messages", "requested_provider": "anthropic"}


def _fallback_agent(**kw):
    return SimpleNamespace(**{"model": "fb-model", "provider": "openrouter", "requested_provider": "openrouter",
                              "base_url": "https://openrouter.ai/api/v1", "api_mode": "chat_completions",
                              "_fallback_activated": True, "_provider_fallback_active": True,
                              "_primary_runtime": dict(PRIMARY), "_rate_limited_until": 0, **kw})


@pytest.mark.parametrize("cooldown_s, pre_agent, evicted", [(60, False, False), (0, True, False), (0, False, True)])
def test_agent_holding_the_primary_cooldown_is_kept(cooldown_s, pre_agent, evicted):
    runner = SimpleNamespace(_evict_cached_agent=MagicMock())
    ctx = TurnContext(source=SessionSource(platform=Platform.LOCAL, chat_id="c"), session_key="k")
    ctx.agent_holder[0] = _fallback_agent(_pre_agent_fallback=pre_agent)
    ctx.agent_holder[0]._rate_limited_until = hermes_time.deadline_clock() + cooldown_s if cooldown_s else 0
    ctx.result_holder[0] = {"final_response": "ok"}
    GatewayTurnMixin._run_agent_evict_on_fallback(runner, ctx)
    assert runner._evict_cached_agent.called is evicted


def test_session_route_stays_on_the_primary_after_a_fallback_turn(tmp_path):
    from persistence.gateway.routing import resume_route
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "s1", "telegram", model="claude-opus-4-6")
        GatewayTurnPrepareMixin._sync_session_model_from_agent(SimpleNamespace(persistence=db), "s1", _fallback_agent())
        record = db.sessions.get("s1")
        model, route = resume_route(record.model_config, model=record.model)
        assert (record.model, model, route.provider) == ("fb-model", "claude-opus-4-6", "anthropic")
        # A route resolution already fell back on is re-resolved every turn: never persisted.
        pre_agent = _fallback_agent(_pre_agent_fallback=True, _fallback_activated=False, _provider_fallback_active=False)
        GatewayTurnPrepareMixin._sync_session_model_from_agent(SimpleNamespace(persistence=db), "s1", pre_agent)
        assert db.sessions.get("s1").model_config == record.model_config
    finally:
        db.close()


def test_gateway_resolution_checks_the_pool_for_the_primary_model():
    import gateway.run as gateway_run
    seen = {}

    def resolve(_config, **kw):
        seen.update(kw)
        return {"provider": "anthropic", "api_key": "k", "base_url": "u", "api_mode": "anthropic_messages"}, None

    with patch("hermes_cli.runtime_provider.resolve_runtime_with_fallback", side_effect=resolve), \
         patch("hermes_cli.runtime_provider._get_model_config", return_value={"default": "claude-opus-4-6"}), \
         patch.object(gateway_run, "_load_gateway_config", return_value={}):
        gateway_run._resolve_runtime_agent_kwargs()
    assert seen["target_model"] == "claude-opus-4-6"


def test_resolution_fallback_is_announced_once_while_the_primary_stays_benched():
    from gateway.run_turn_runner import TurnRunner

    runner = _runner_with_real_runtime_resolution()
    runner._agent_cache_lock = threading.Lock()  # a real cache, so turn two can reuse turn one's agent
    fb = {"provider": "openrouter", "model": "fb-model", "api_key": "k", "base_url": "u"}

    def turn():
        ctx = TurnContext(
            source=SessionSource(platform=Platform.LOCAL, chat_id="c", user_id="u"), message="hi", history=[],
            session_id="sid", session_key="test-session-key", user_config={}, AIAgent=_RecordingAgent,
            resolve_display_setting=lambda *_a: False, _run_still_current=lambda: True,
            _hooks_ref=SimpleNamespace(loaded_hooks=False))
        assert TurnRunner(runner, ctx).run_sync()["final_response"] == "ok"
        return ctx.agent_holder[0]

    def primary_benched(**kw):
        if kw.get("requested") is None:
            raise AuthError("pool benched")
        return dict(fb)

    with patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=primary_benched), \
         patch("hermes_cli.runtime_provider._get_model_config", return_value={"provider": "anthropic", "default": "claude-opus-4-6"}), \
         patch("gateway.run._load_gateway_config", return_value={"fallback_providers": [{"provider": "openrouter", "model": "fb-model"}]}), \
         patch("gateway.run._resolve_gateway_model", return_value="claude-opus-4-6"), \
         patch("gateway.run._get_channel_override", return_value=None):
        first = turn()
        assert first._pending_fallback_notice
        first._pending_fallback_notice = None  # consumed by the turn's run
        assert turn() is first and first._pending_fallback_notice is None
