"""Regression test for #150445: primary_runtime_snapshot handles missing _anthropic_* attrs."""

from types import SimpleNamespace

from agent.primary_runtime_snapshot import _build_primary_runtime_snapshot


def test_build_primary_runtime_snapshot_handles_missing_anthropic_attrs():
    agent = SimpleNamespace(
        model="claude-sonnet-4-6",
        provider="anthropic",
        requested_provider="anthropic",
        api_key="sk-test",
        base_url="https://api.anthropic.com",
        api_mode="anthropic_messages",
        client=None,
        _client_kwargs={},
        provider_routing=None,
        fallback_model=None,
        _fallback_activated=False,
        _fallback_probe_attempts=0,
        _last_fallback_probe_at=0.0,
        _use_prompt_caching=False,
        _use_native_cache_layout=False,
        context_compressor=None,
    )
    rt = _build_primary_runtime_snapshot(agent, "anthropic_messages")
    assert rt["anthropic_api_key"] == "sk-test"
    assert rt["anthropic_base_url"] == "https://api.anthropic.com"
    assert rt["is_anthropic_oauth"] is False
