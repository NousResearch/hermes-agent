"""Only a child's own actual dispatched route is retained."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.subagents.sessions import _wire_effort, record_child_route, stored_child_route
from persistence.workers.vocabulary import SUBAGENT_ROUTE_MODEL_CONFIG_KEY


@pytest.mark.parametrize(("kwargs", "effort"), [
    ({"reasoning_effort": "high"}, "high"),
    ({"extra_body": {"reasoning": {"effort": "max"}}}, "max"),
    ({"reasoning": {"enabled": False}}, "none"),
    ({"thinking": {"type": "enabled", "budget_tokens": 4096}}, "4096 tokens"),
    ({"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}, "low"),
    ({"additionalModelRequestFields": {"thinking": {"type": "enabled", "budget_tokens": 1024}}}, "1024 tokens"),
    ({"extra_body": {"google": {"thinking_config": {"thinking_level": "HIGH"}}}}, "HIGH"),
    ({"additionalModelRequestFields": {"reasoningConfig": {"type": "enabled", "maxReasoningEffort": "high"}}}, "high"),
    ({"reasoning_effort": 50}, "50"),
    ({"model": "m"}, None),
])
def test_wire_effort(kwargs, effort):
    assert _wire_effort(kwargs) == effort


def test_independent_child_routes_then_fallback(monkeypatch):
    monkeypatch.setattr("agent.agent_init_session.agent_interface", lambda child: child.persistence)
    monkeypatch.setattr("agent.models_dev.get_model_capabilities", lambda *_a, **_kw: None)
    fast_store, deep_store = Mock(), Mock()
    fast = SimpleNamespace(_subagent_id="one", session_id="s1", provider="p-fast", model="m-fast",
                           reasoning_config={"enabled": True, "effort": "max"}, persistence=fast_store)
    deep = SimpleNamespace(_subagent_id="two", session_id="s2", provider="p-deep", model="m-deep",
                           reasoning_config={"enabled": True, "effort": "low"}, persistence=deep_store)
    first = {"model": "m-fast", "extra_body": {"reasoning": {"effort": "low"}}}
    record_child_route(fast, first)
    record_child_route(deep, {"model": "m-deep", "reasoning": {"effort": "max"}})
    fast_store.sessions.patch_model_config.assert_called_once_with("s1", {
        SUBAGENT_ROUTE_MODEL_CONFIG_KEY: {"model": "m-fast", "provider": "p-fast", "effort": "low"},
    })
    deep_store.sessions.patch_model_config.assert_called_once_with("s2", {
        SUBAGENT_ROUTE_MODEL_CONFIG_KEY: {"model": "m-deep", "provider": "p-deep", "effort": "max"},
    })
    record_child_route(fast, first)
    assert fast_store.sessions.patch_model_config.call_count == 1
    fast.model, fast.provider = "m-fallback", "p-fallback"
    record_child_route(fast, {"model": "m-fallback"})
    fast_store.sessions.patch_model_config.assert_called_with("s1", {
        SUBAGENT_ROUTE_MODEL_CONFIG_KEY: {"model": "m-fallback", "provider": "p-fallback", "effort": "provider_default"},
    })
    # A rotated child writes its own new segment even when the route is unchanged.
    fast.session_id = "s1-tip"
    record_child_route(fast, {"model": "m-fallback"})
    assert fast_store.sessions.patch_model_config.call_args.args[0] == "s1-tip"
    deep_store.sessions.patch_model_config.assert_called_once()


def test_unsupported_and_unknown_history(monkeypatch):
    monkeypatch.setattr("agent.agent_init_session.agent_interface", lambda child: child.persistence)
    monkeypatch.setattr("agent.models_dev.get_model_capabilities", lambda *_a, **_kw: SimpleNamespace(supports_reasoning=False))
    store = Mock()
    child = SimpleNamespace(_subagent_id="one", session_id="s1", provider="p", model="m", persistence=store)
    record_child_route(child, {"model": "m"})
    stamp = store.sessions.patch_model_config.call_args.args[1]
    assert stamp[SUBAGENT_ROUTE_MODEL_CONFIG_KEY]["effort"] == "unsupported"
    row = SimpleNamespace(model_config=stamp, model="old", billing_provider="old", ended_at=10)
    assert stored_child_route(row) == {"model": "m", "provider": "p", "effort": "unsupported", "finished": True}
    row.model_config = {"reasoning_config": {"enabled": True, "effort": "max"}}
    assert stored_child_route(row) == {"model": "old", "provider": "old", "effort": None, "finished": True}
    parent = SimpleNamespace(session_id="parent", persistence=store)
    record_child_route(parent, {"model": "parent"})
    store.sessions.patch_model_config.assert_called_once()
