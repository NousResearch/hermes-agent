"""Tests for TTL-gated warm cache-parity fork eligibility and fallback in prepared compaction."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from agent.compaction.modes.warm_fork import (
    WARM_FORK_TTL_MARGIN_SECONDS,
    allow_warm_compaction_fork,
    try_warm_fork_summary,
)
from agent.prompt_cache_clock import CacheWindow


def _agent(*, provider: str = "anthropic", base_url: str = "https://api.anthropic.com", model: str = "claude-sonnet"):
    return SimpleNamespace(provider=provider, base_url=base_url, model=model)


def _comp(*, summary_model: str = ""):
    return SimpleNamespace(summary_model=summary_model)


def test_warm_fork_requires_ttl_margin_same_route_and_non_evicting_provider():
    now = 1_000_000.0
    warm = CacheWindow(guaranteed_until=now + 120.0, estimated_until=now + 300.0, tier="5m", confidence="proven", reason="ok")
    near_expiry = CacheWindow(
        guaranteed_until=now + WARM_FORK_TTL_MARGIN_SECONDS - 5.0,
        estimated_until=now + 300.0, tier="5m", confidence="proven", reason="ok",
    )

    with patch("agent.prompt_cache_clock.cache_window", return_value=warm):
        assert allow_warm_compaction_fork(_agent(), _comp(), now=now) is True
        # Separate summary model -> refuse warm fork (use configured aux route)
        assert allow_warm_compaction_fork(_agent(), _comp(summary_model="deepseek-chat"), now=now) is False
        # xAI single-slot evicting route -> refuse warm fork
        assert allow_warm_compaction_fork(_agent(provider="xai", base_url="https://api.x.ai/v1"), _comp(), now=now) is False

    # Under 30s TTL margin -> refuse warm fork (avoid 1.8x-2.3x expired cache-write penalty)
    with patch("agent.prompt_cache_clock.cache_window", return_value=near_expiry):
        assert allow_warm_compaction_fork(_agent(), _comp(), now=now) is False

    # Unknown cache window -> fail closed
    with patch("agent.prompt_cache_clock.cache_window", return_value=None):
        assert allow_warm_compaction_fork(_agent(), _comp(), now=now) is False


def test_try_warm_fork_summary_uses_skip_cache_write_and_falls_back_on_none():
    now = 1_000_000.0
    warm = CacheWindow(guaranteed_until=now + 120.0, estimated_until=now + 300.0, tier="5m", confidence="proven", reason="ok")
    with (
        patch("agent.prompt_cache_clock.cache_window", return_value=warm),
        patch("agent.compaction.modes.warm_fork.time.time", return_value=now),
        patch("agent.side_question_request.capture_turn", return_value="CAP") as m_cap,
        patch("agent.side_question_request.ask_text_only", return_value="## Goal\nShip it.") as m_ask,
    ):
        res = try_warm_fork_summary(_agent(), _comp(), [{"role": "user", "content": "hi"}], focus_topic="locks")
        assert res == "## Goal\nShip it."
        m_cap.assert_called_once()
        assert m_ask.call_args.kwargs["skip_cache_write"] is True
        assert m_ask.call_args.kwargs["task"] == "compression"

    # When ask_text_only returns None (e.g. tool-call-only reply or timeout), returns None for clean fallback
    with (
        patch("agent.prompt_cache_clock.cache_window", return_value=warm),
        patch("agent.compaction.modes.warm_fork.time.time", return_value=now),
        patch("agent.side_question_request.capture_turn", return_value="CAP"),
        patch("agent.side_question_request.ask_text_only", return_value=None),
    ):
        assert try_warm_fork_summary(_agent(), _comp(), [{"role": "user", "content": "hi"}]) is None
