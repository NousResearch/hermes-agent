"""A pool plugin can correlate a failed attempt and skip a stale route before binding."""
from types import SimpleNamespace

from agent import chat_completion_helpers as helpers, route_binding
from agent.error_classifier import FailoverReason, classify_api_error
from hermes_cli import plugins


def test_error_hook_distinguishes_sessions_on_the_same_route(monkeypatch):
    manager = plugins.PluginManager()
    monkeypatch.setattr(plugins, "_plugin_manager", manager)
    seen = []

    def observe(session_id, retry_count, max_retries, **kwargs):
        seen.append((session_id, retry_count, max_retries))

    manager._hooks["transform_api_error_classification"] = [observe]
    for session, retry in [("first", 1), ("second", 0), ("first", 2)]:
        classify_api_error(RuntimeError("busy"), provider="example", model="small",
                           session_id=session, retry_count=retry, max_retries=3)
    assert seen == [("first", 1, 3), ("second", 0, 3), ("first", 2, 3)]


def test_quota_change_skips_only_the_stale_candidate(monkeypatch):
    manager = plugins.PluginManager()
    monkeypatch.setattr(plugins, "_plugin_manager", manager)
    chain = [dict(provider=p, model="small") for p in ("spent", "ready")]
    agent = SimpleNamespace(session_id="child", provider="primary", model="large",
                            _fallback_index=0, _fallback_chain=chain)
    seen, bound = [], []

    def filter_candidate(**event):
        seen.append({k: v for k, v in event.items() if k != "telemetry_schema_version"})
        return {"skip": True if event["candidate_provider"] == "spent" else "false"}

    manager._hooks["filter_fallback_candidate"] = [filter_candidate]
    monkeypatch.setattr(helpers, "_should_skip_fallback_candidate", lambda *args: False)
    # Simulate an unconfigured final client to exercise normal chain exhaustion.
    monkeypatch.setattr(route_binding, "bind_route_entry", lambda a, entry, p, m: bound.append(p))
    assert not helpers.try_activate_fallback(agent, FailoverReason.overloaded)
    assert bound == ["ready"]
    assert seen == [dict(session_id="child", provider="primary", model="large",
                         candidate_provider=p, candidate_model="small", reason="overloaded")
                    for p in ("spent", "ready")]
    assert agent.provider == "primary"
