"""In a chat, ``/reload mcp`` asks the MCP-reload confirmation and ``/reload skills`` rescans, exactly
as /reload-mcp and /reload-skills did; bare ``/reload`` lists the two."""
from unittest.mock import AsyncMock

import pytest

from tests.gateway.test_unknown_command import _make_event, _make_runner


@pytest.mark.asyncio
@pytest.mark.parametrize("text, handler", [
    ("/reload mcp", "_handle_reload_mcp_command"), ("/reload_skills", None),
    ("/reload skills", "_handle_reload_skills_command")])
async def test_chat_reload_subcommand_reaches_the_old_handler(text, handler):
    runner = _make_runner()
    runner._run_agent = AsyncMock(side_effect=AssertionError("reached the agent"))
    for name in ("_handle_reload_mcp_command", "_handle_reload_skills_command"):
        setattr(runner, name, AsyncMock(return_value=name))
    result = await runner._handle_message(_make_event(text))
    if handler is None:
        assert result == "`/reload-skills` is now `/reload skills`."
    else:
        assert result == handler


@pytest.mark.asyncio
async def test_chat_reload_mcp_asks_before_reloading():
    runner = _make_runner()
    runner._read_user_config = dict
    runner._execute_mcp_reload = AsyncMock(side_effect=AssertionError("reloaded without asking"))
    runner._request_slash_confirm = AsyncMock(return_value="asked")
    assert await runner._handle_message(_make_event("/reload mcp")) == "asked"
    assert runner._request_slash_confirm.await_args.kwargs["title"] == "/reload mcp"


@pytest.mark.asyncio
async def test_bare_chat_reload_lists_its_subcommands():
    runner = _make_runner()
    result = await runner._handle_message(_make_event("/reload"))
    assert "/reload mcp" in result and "/reload skills" in result


def test_a_member_allowed_reload_answers_the_reload_mcp_confirm(monkeypatch):
    """With slash gating on and ``user_allowed_commands: [reload]``, a non-admin who may type
    ``/reload mcp`` may also answer its confirmation: the prompt records ``reload``, not a retired name."""
    import asyncio

    from tests.gateway.test_approval_answer_slash_gate import ADMIN, MEMBER, _event, _runner
    from approval import slash_confirm

    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
    slash_confirm._pending.clear()
    runner = _runner({"allow_admin_from": [ADMIN], "user_allowed_commands": ["reload"]})
    runner._read_user_config = dict
    runner._execute_mcp_reload = AsyncMock(return_value="reloaded")
    key = runner._session_key_for_source(_event(MEMBER, "").source)
    try:
        asyncio.run(runner._handle_reload_mcp_command(_event(MEMBER, "/reload mcp")))
        assert slash_confirm.get_pending(key)
        asyncio.run(runner._hm_slash_confirm_reply(_event(MEMBER, "/approve"), key))
        runner._execute_mcp_reload.assert_awaited_once()
    finally:
        slash_confirm._pending.clear()
