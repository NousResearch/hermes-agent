"""Reopened local sessions use their persisted usage anchor in /context, /usage and /status (#176992)."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from gateway.session import SessionEntry, build_session_key
from tests.gateway.test_status_command import _make_event, _make_runner, _make_source, _row

_MODEL = "openai/gpt-test"
_ANCHOR = 68_050


def _entry() -> SessionEntry:
    return SessionEntry(
        session_key=build_session_key(_make_source()),
        session_id="sess-reopened",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
    )


def _route_context() -> SimpleNamespace:
    return SimpleNamespace(model=_MODEL, context_length=200_000, context_source="config")


def _runner_with_anchor(monkeypatch):
    entry = _entry()
    runner = _make_runner(entry)
    runner.persistence.aio.sessions.get.return_value = _row(model=_MODEL)
    runner._resolve_route_context = AsyncMock(return_value=_route_context())
    runner.session_store.load_transcript.return_value = [
        {"role": "user", "content": "check the build"},
        {"role": "assistant", "content": "Reading the log."},
        {"role": "tool", "content": "ok", "tool_call_id": "t1"},
        {"role": "assistant", "content": "Done."},
    ]
    monkeypatch.setattr(
        "agent.compaction.usage_anchor.persisted_anchor_tokens",
        lambda *_args, **_kwargs: _ANCHOR,
    )
    return runner


@pytest.mark.asyncio
async def test_context_uses_persisted_anchor_after_reopen(monkeypatch):
    runner = _runner_with_anchor(monkeypatch)

    result = await runner._handle_context_command(_make_event("/context"))

    assert "In use: 68,050 / 200,000" in result


@pytest.mark.asyncio
async def test_status_uses_persisted_anchor_after_reopen(monkeypatch):
    runner = _runner_with_anchor(monkeypatch)

    result = await runner._handle_status_command(_make_event("/status"))

    assert "**Context:** 68,050 / 200,000" in result


@pytest.mark.asyncio
async def test_usage_uses_persisted_anchor_after_reopen(monkeypatch):
    runner = _runner_with_anchor(monkeypatch)
    runner._account_usage_view = lambda _source: None
    runner._usage_account_blocks = AsyncMock(return_value=([], []))

    result = await runner._handle_usage_command(_make_event("/usage"))

    assert "Messages: 3" in result
    assert "Context: 68,050 / 200,000 (34%)" in result
    assert "Estimated context" not in result
