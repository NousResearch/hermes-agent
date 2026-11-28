"""A retired slash name in a chat answers its rename line and never reaches a handler or the agent."""
from unittest.mock import AsyncMock

import pytest

from gateway.session import build_session_key
from hermes_cli.commands import RETIRED_COMMANDS, retired_command_notice
from tests.gateway.test_unknown_command import _make_event, _make_runner, _make_source


@pytest.mark.asyncio
@pytest.mark.parametrize("typed", sorted(RETIRED_COMMANDS))
async def test_idle_chat_answers_retired_name(typed):
    runner = _make_runner()
    runner._run_agent = AsyncMock(side_effect=AssertionError("retired command reached the agent"))
    result = await runner._handle_message(_make_event(f"/{typed.replace('-', '_')} telegram"))
    assert result == retired_command_notice(typed)


@pytest.mark.asyncio
async def test_busy_chat_answers_retired_name_without_queueing():
    runner = _make_runner()
    key = build_session_key(_make_source())
    runner._running_agents[key] = AsyncMock()
    typed = "platform"
    result = await runner._handle_message(_make_event(f"/{typed}"))
    assert result == retired_command_notice(typed)
    assert key not in runner._pending_messages


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["/platforms", "/platforms list"])
async def test_chat_platforms_shows_adapter_status(text):
    runner = _make_runner()
    runner._failed_platforms = {}
    result = await runner._handle_message(_make_event(text))
    assert "telegram" in result and "Unknown command" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("typed, retired", [("/platform", "platform"), ("/snaps", "snapshot")])
async def test_quick_alias_cannot_claim_or_reach_a_retired_name(typed, retired):
    """A quick alias named like a retired command, or targeting one, still only answers the notice."""
    runner = _make_runner()
    runner._run_agent = AsyncMock(side_effect=AssertionError("retired command reached the agent"))
    runner._hm_quick_commands = lambda: {
        "platform": {"type": "alias", "target": "/status"}, "snaps": {"type": "alias", "target": "/snapshot list"}}
    result = await runner._handle_message(_make_event(typed))
    assert result == retired_command_notice(retired)
