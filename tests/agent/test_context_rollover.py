"""Behavior contracts for the bounded automatic pre-budget rollover policy."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.context_rollover import should_force_hard_pre_budget_rollover


def _agent(**overrides):
    values = {
        "context_compressor": SimpleNamespace(threshold_tokens=60_000),
        "compression_enabled": True,
        "_session_db": object(),
        "session_id": "parent",
        "compression_in_place": True,
        "api_mode": "chat_completions",
        "provider": "openrouter",
        "platform": "cli",
        "is_subagent": False,
        "_review_defer_compaction_before_first_response": False,
        "_turn_received_provider_response": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.fixture(autouse=True)
def _attended_cli_surface(monkeypatch):
    monkeypatch.setenv("HERMES_SESSION_SOURCE", "cli")
    monkeypatch.delenv("HERMES_SESSION_SOURCE_EXPLICIT", raising=False)
    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)
    monkeypatch.delenv("HERMES_PLATFORM", raising=False)


def test_attended_persistent_threshold_pass_requests_rollover():
    agent = _agent()

    assert should_force_hard_pre_budget_rollover(
        agent, trigger="pre_api", approx_tokens=60_000
    ) is True
    assert should_force_hard_pre_budget_rollover(
        agent, trigger="pre_api", approx_tokens=59_999
    ) is False
    assert should_force_hard_pre_budget_rollover(
        agent, trigger="manual", approx_tokens=60_000
    ) is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"provider": "moa"},
        {"platform": "subagent"},
        {"is_subagent": True},
        {"_review_defer_compaction_before_first_response": True},
        {"_hard_pre_budget_rollover_session_id": "parent"},
        {"compression_in_place": False},
        {"_session_db": None},
    ],
)
def test_delegated_council_review_and_unavailable_paths_are_unchanged(overrides):
    assert should_force_hard_pre_budget_rollover(
        _agent(**overrides), trigger="turn_start_threshold", approx_tokens=60_000
    ) is False


def test_non_attended_source_is_unchanged(monkeypatch):
    monkeypatch.setenv("HERMES_SESSION_SOURCE", "tool")

    assert should_force_hard_pre_budget_rollover(
        _agent(), trigger="post_tool", approx_tokens=60_000
    ) is False
