"""Regression tests for #168280: providers.<id>.request_timeout_seconds raises
implicit Responses TTFB and cloud stale-stream watchdogs when no explicit
stale_timeout_seconds is set."""

from __future__ import annotations

from types import SimpleNamespace

from agent.chat_completion_helpers import (
    _cloud_stale_timeout_for,
    _resolve_nonstream_watchdogs,
)


def _fake_agent(provider="custom", model="gpt-5.5", api_mode="codex_responses"):
    agent = SimpleNamespace(
        provider=provider,
        model=model,
        api_mode=api_mode,
        base_url="https://api.example.com/v1",
        reasoning_config=None,
        _run_budget_deadline=None,
    )
    agent._compute_non_stream_stale_timeout = lambda api_kwargs: _cloud_stale_timeout_for(agent, api_kwargs)
    return agent


def test_cloud_stale_timeout_honors_explicit_request_timeout(monkeypatch):
    monkeypatch.delenv("HERMES_STREAM_STALE_TIMEOUT", raising=False)
    monkeypatch.setattr("agent.chat_completion_helpers.get_provider_stale_timeout", lambda *a: None)
    monkeypatch.setattr("agent.chat_completion_helpers.get_provider_request_timeout", lambda *a: 600.0)

    agent = _fake_agent(provider="custom", model="gpt-4o", api_mode="chat_completions")
    timeout = _cloud_stale_timeout_for(agent, {"messages": [{"role": "user", "content": "hi"}]})
    assert timeout == 600.0


def test_explicit_stale_timeout_still_wins_over_request_timeout(monkeypatch):
    monkeypatch.delenv("HERMES_STREAM_STALE_TIMEOUT", raising=False)
    monkeypatch.setattr("agent.chat_completion_helpers.get_provider_stale_timeout", lambda *a: 45.0)
    monkeypatch.setattr("agent.chat_completion_helpers.get_provider_request_timeout", lambda *a: 600.0)

    agent = _fake_agent(provider="custom", model="gpt-4o", api_mode="chat_completions")
    timeout = _cloud_stale_timeout_for(agent, {"messages": [{"role": "user", "content": "hi"}]})
    assert timeout == 45.0


def test_responses_ttfb_watchdog_honors_explicit_request_timeout(monkeypatch):
    monkeypatch.delenv("HERMES_CODEX_TTFB_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("HERMES_STREAM_STALE_TIMEOUT", raising=False)
    monkeypatch.setattr("agent.chat_completion_helpers.get_provider_stale_timeout", lambda *a: None)
    monkeypatch.setattr("agent.chat_completion_helpers.get_provider_request_timeout", lambda *a: 400.0)

    agent = _fake_agent(provider="custom", model="gpt-5.5", api_mode="codex_responses")
    watchdogs = _resolve_nonstream_watchdogs(agent, {"input": "Analyze this design."})
    assert watchdogs.ttfb_enabled is True
    assert watchdogs.ttfb_timeout == 400.0
    assert watchdogs.stale_timeout >= 400.0


def test_responses_ttfb_watchdog_keeps_explicit_env_override(monkeypatch):
    monkeypatch.setenv("HERMES_CODEX_TTFB_TIMEOUT_SECONDS", "90")
    monkeypatch.setattr("agent.chat_completion_helpers.get_provider_stale_timeout", lambda *a: None)
    monkeypatch.setattr("agent.chat_completion_helpers.get_provider_request_timeout", lambda *a: 400.0)

    agent = _fake_agent(provider="custom", model="gpt-5.5", api_mode="codex_responses")
    watchdogs = _resolve_nonstream_watchdogs(agent, {"input": "Analyze this design."})
    assert watchdogs.ttfb_timeout == 90.0


def test_responses_ttfb_watchdog_keeps_explicit_ceiling(monkeypatch):
    monkeypatch.delenv("HERMES_CODEX_TTFB_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("HERMES_STREAM_STALE_TIMEOUT", raising=False)
    monkeypatch.setenv("HERMES_CODEX_TTFB_MAX_SECONDS", "60")
    monkeypatch.setattr("agent.chat_completion_helpers.get_provider_stale_timeout", lambda *a: None)
    monkeypatch.setattr("agent.chat_completion_helpers.get_provider_request_timeout", lambda *a: 400.0)

    agent = _fake_agent()
    watchdogs = _resolve_nonstream_watchdogs(agent, {"input": "Analyze this design."})
    assert watchdogs.ttfb_enabled is True
    assert watchdogs.ttfb_timeout == 60.0

    monkeypatch.setenv("HERMES_CODEX_TTFB_MAX_SECONDS", "450")
    watchdogs = _resolve_nonstream_watchdogs(agent, {"input": "Analyze this design."})
    assert watchdogs.ttfb_timeout == 400.0
