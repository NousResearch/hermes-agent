"""Tests for TTL-gated warm cache-parity fork eligibility, boundary safety, redaction, and fallback."""
from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import patch

from agent.compaction.context_compressor import ContextCompressor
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


_CLEAN_PREFIX = [
    {"role": "user", "content": "Inspect token_lease.py"},
    {"role": "assistant", "content": "Checked token_lease.py and found the epoch mismatch."},
]


def test_warm_fork_guards_ttl_route_aux_config_unsafe_providers_and_trailing_tools():
    now = 1_000_000.0
    warm = CacheWindow(guaranteed_until=now + 120.0, estimated_until=now + 300.0, tier="5m", confidence="proven", reason="ok")
    near_expiry = CacheWindow(
        guaranteed_until=now + WARM_FORK_TTL_MARGIN_SECONDS - 5.0,
        estimated_until=now + 300.0, tier="5m", confidence="proven", reason="ok",
    )

    with (
        patch("agent.prompt_cache_clock.cache_window", return_value=warm),
        patch("agent.compaction.modes.warm_fork._configured_compression_override", return_value=("", "")),
    ):
        assert allow_warm_compaction_fork(_agent(), _comp(), _CLEAN_PREFIX, now=now) is True
        # Trailing tool result -> refuse (trim_snapshot_for_fork would silently drop it)
        trailing_tool = [*_CLEAN_PREFIX, {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
        assert allow_warm_compaction_fork(_agent(), _comp(), trailing_tool, now=now) is False
        # xAI / Grok / xai-oauth / local single-GPU routes -> refuse
        assert allow_warm_compaction_fork(_agent(provider="xai-oauth"), _comp(), _CLEAN_PREFIX, now=now) is False
        assert allow_warm_compaction_fork(_agent(provider="openrouter", model="x-ai/grok-4"), _comp(), _CLEAN_PREFIX, now=now) is False
        assert allow_warm_compaction_fork(_agent(provider="ollama", base_url="http://127.0.0.1:11434/v1"), _comp(), _CLEAN_PREFIX, now=now) is False

    # Configured auxiliary.compression.provider override -> refuse
    with (
        patch("agent.prompt_cache_clock.cache_window", return_value=warm),
        patch("agent.compaction.modes.warm_fork._configured_compression_override", return_value=("openrouter", "")),
    ):
        assert allow_warm_compaction_fork(_agent(provider="anthropic"), _comp(), _CLEAN_PREFIX, now=now) is False

    # Under 30s TTL margin -> refuse
    with (
        patch("agent.prompt_cache_clock.cache_window", return_value=near_expiry),
        patch("agent.compaction.modes.warm_fork._configured_compression_override", return_value=("", "")),
    ):
        assert allow_warm_compaction_fork(_agent(), _comp(), _CLEAN_PREFIX, now=now) is False


def test_try_warm_fork_rejects_refusals_short_replies_and_cancellation():
    now = 1_000_000.0
    warm = CacheWindow(guaranteed_until=now + 120.0, estimated_until=now + 300.0, tier="5m", confidence="proven", reason="ok")
    valid_body = "## Goal\nFix the compare-and-swap epoch race in src/auth/token_lease.py on port 9443."

    with (
        patch("agent.prompt_cache_clock.cache_window", return_value=warm),
        patch("agent.compaction.modes.warm_fork._configured_compression_override", return_value=("", "")),
        patch("agent.compaction.modes.warm_fork.time.time", return_value=now),
        patch("agent.side_question_request.capture_turn", return_value="CAP"),
        patch("agent.side_question_request.ask_text_only", return_value=valid_body) as m_ask,
    ):
        assert try_warm_fork_summary(_agent(), _comp(), _CLEAN_PREFIX, focus_topic="locks") == valid_body
        assert m_ask.call_args.kwargs["skip_cache_write"] is True

        # Cancelled pass returns None without calling ask_text_only
        ev = threading.Event()
        ev.set()
        assert try_warm_fork_summary(_agent(), _comp(), _CLEAN_PREFIX, cancel_event=ev) is None

    # Refusal or truncated short text returns None for clean fallback
    for bad in ("I'm sorry, I cannot summarize that.", "Short.", None):
        with (
            patch("agent.prompt_cache_clock.cache_window", return_value=warm),
            patch("agent.compaction.modes.warm_fork._configured_compression_override", return_value=("", "")),
            patch("agent.compaction.modes.warm_fork.time.time", return_value=now),
            patch("agent.side_question_request.capture_turn", return_value="CAP"),
            patch("agent.side_question_request.ask_text_only", return_value=bad),
        ):
            assert try_warm_fork_summary(_agent(), _comp(), _CLEAN_PREFIX) is None


def test_warm_fork_text_passes_through_generate_summary_redaction():
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=128_000):
        cc = ContextCompressor(model="test/model", quiet_mode=True)
    leaked = "## Goal\nChecked config using token ghp_1234567890abcdefghijklmnopqrstuvwxyz1234 in src/app.py."
    out = cc._generate_summary(_CLEAN_PREFIX, warm_fork_fn=lambda: leaked)
    assert out is not None
    assert "ghp_1234567890abcdefghijklmnopqrstuvwxyz1234" not in out
    assert "src/app.py" in out
