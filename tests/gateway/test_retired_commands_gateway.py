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


class _Authority:
    """Enough authority for a rename notice, which answers before any session is read."""

    def __init__(self, home):
        self.profile_id = str(home)

    def authorize(self, *_args):
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize("typed", ["go", "snapshot"])
async def test_owner_slash_exec_stops_an_alias_chain_at_a_retired_name(tmp_path, monkeypatch, typed):
    """``slash.exec`` checks the typed name, then each quick-alias hop before following it: ``go`` ->
    ``/snapshot`` -> ``/status`` answers the rename instead of running /status, and a cyclic alias
    named after a retired command answers it instead of refusing the cycle."""
    import json
    import types

    from gateway.session_commands import execute_command

    (tmp_path / "config.yaml").write_text(json.dumps({"quick_commands": {
        "go": {"type": "alias", "target": "/snapshot"},
        "snapshot": {"type": "alias", "target": "/snapshot list"} if typed == "snapshot"
        else {"type": "alias", "target": "/status"}}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    connection = types.SimpleNamespace(authority=_Authority(tmp_path), actor=None, subscriptions=set())
    result = await execute_command(connection, types.SimpleNamespace(session_id="s"), {"command": f"/{typed}"})
    assert result == {"type": "exec", "output": retired_command_notice("snapshot")}
