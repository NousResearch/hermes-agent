"""/context reports the percentage of the threshold that is actually in force.

``compression.threshold_tokens`` caps ``threshold_tokens`` below the ratio-derived value, so
printing ``threshold_percent`` next to the capped token count describes a threshold that is not
the one the compressor will act on (#170657).
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.config import Platform
from gateway.session import SessionEntry, build_session_key
from tests.gateway.test_status_command import _make_event, _make_runner, _make_source

WINDOW = 131_072


def _agent(threshold_tokens: int, threshold_percent: float, used: int = 15_404) -> SimpleNamespace:
    compressor = SimpleNamespace(
        model="qwen3.8:27b-q8_0-128k", provider="ollama", base_url="http://localhost:11434",
        last_prompt_tokens=used, context_length=WINDOW, _config_context_length=WINDOW,
        threshold_tokens=threshold_tokens, threshold_percent=threshold_percent,
        compression_count=0, _last_compression_savings_pct=None)
    return SimpleNamespace(
        model="qwen3.8:27b-q8_0-128k", provider="ollama", base_url="http://localhost:11434",
        context_compressor=compressor, interrupt=lambda *a, **k: None,
        session_api_calls=1, session_input_tokens=used, session_output_tokens=100,
        session_reasoning_tokens=0, session_total_tokens=used + 100,
        session_cache_read_tokens=0, session_cache_write_tokens=0)


def _runner():
    entry = SessionEntry(session_key=build_session_key(_make_source()), session_id="sess-threshold",
                         created_at=datetime.now(), updated_at=datetime.now(), platform=Platform.TELEGRAM,
                         chat_type="dm")
    entry.last_prompt_tokens = 15_404
    return _make_runner(entry)


async def _context_lines(agent) -> list[str]:
    runner = _runner()
    with patch.object(type(runner), "_resident_agent_for", lambda self, key: agent, create=True), \
            patch.object(type(runner), "_context_breakdown_block", lambda self, *a: [], create=True):
        result = await runner._handle_context_command(_make_event("/context"))
    return result.splitlines()


def _threshold_line(lines: list[str]) -> str:
    return next(line for line in lines if "Auto-compresses at" in line)


@pytest.mark.asyncio
async def test_context_reports_the_capped_threshold_as_a_percentage_of_the_window():
    """90,000 of a 131,072 window is 69%, not the configured 75% ratio."""
    lines = await _context_lines(_agent(threshold_tokens=90_000, threshold_percent=0.75))
    line = _threshold_line(lines)
    assert "Auto-compresses at: 90,000 (69%)" in line


@pytest.mark.asyncio
async def test_context_keeps_the_ratio_when_no_cap_narrows_the_threshold():
    """Without a cap the ratio and the token count agree, so the display is unchanged."""
    lines = await _context_lines(_agent(threshold_tokens=98_304, threshold_percent=0.75))
    assert "Auto-compresses at: 98,304 (75%)" in _threshold_line(lines)


@pytest.mark.asyncio
async def test_context_over_threshold_banner_reports_the_capped_percentage():
    """The over-threshold banner uses the same figure, so it must follow the cap too."""
    lines = await _context_lines(_agent(threshold_tokens=15_000, threshold_percent=0.75))
    banner = next(line for line in lines if "Over auto-compression threshold" in line)
    assert "15,000, 11%" in banner


@pytest.mark.asyncio
async def test_context_falls_back_to_the_ratio_without_a_window():
    """An unknown window cannot yield a percentage, so the configured ratio stands."""
    agent = _agent(threshold_tokens=90_000, threshold_percent=0.75)
    agent.context_compressor.context_length = 0
    lines = await _context_lines(agent)
    assert "(75%)" in _threshold_line(lines)
