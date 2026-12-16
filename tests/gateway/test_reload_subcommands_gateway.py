"""In a chat, ``/reload mcp`` asks the MCP-reload confirmation and ``/reload skills`` rescans, exactly
as /reload-mcp and /reload-skills did; bare ``/reload`` lists the two."""
from unittest.mock import AsyncMock, MagicMock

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
@pytest.mark.parametrize("saved", [True, False])
async def test_an_always_answer_says_whether_the_prompt_is_now_off(monkeypatch, saved):
    """"Always" runs the reload, then promises silence only when the opt-out reached config.yaml."""
    from agent.i18n import t

    if not saved:
        monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")  # --ignore-user-config refuses every config write
    runner = _make_runner()
    runner._read_user_config = dict
    runner._execute_mcp_reload = AsyncMock(return_value="reloaded")
    runner._request_slash_confirm = AsyncMock(return_value="asked")
    await runner._handle_message(_make_event("/reload mcp"))

    reply = await runner._request_slash_confirm.await_args.kwargs["handler"]("always")

    runner._execute_mcp_reload.assert_awaited_once()
    followup = t("gateway.reload_mcp.always_followup" if saved else "gateway.reload_mcp.always_save_failed")
    assert reply == f"reloaded\n\n{followup}"


@pytest.mark.asyncio
@pytest.mark.parametrize("text, gate, reloads", [
    ("/reload mcp now", True, True),  # a typed consent needs no prompt
    ("/reload mcp cancel", False, False),  # a typed cancel cancels, also with the prompt off
    ("/reload mcp nevermind", True, False)])
async def test_a_word_typed_after_reload_mcp_is_its_answer(text, gate, reloads):
    from agent.i18n import t

    runner = _make_runner()
    runner._read_user_config = lambda: {"approvals": {"mcp_reload_confirm": gate}}
    runner._execute_mcp_reload = AsyncMock(return_value="reloaded")
    runner._request_slash_confirm = AsyncMock(side_effect=AssertionError("asked again"))

    reply = await runner._handle_message(_make_event(text))

    assert reply == ("reloaded" if reloads else t("gateway.reload_mcp.cancelled"))
    assert runner._execute_mcp_reload.await_count == int(reloads)


@pytest.mark.asyncio
async def test_a_typed_always_reloads_then_saves_the_opt_out():
    from agent.i18n import t
    from hermes_cli.config import load_config

    runner = _make_runner()
    runner._read_user_config = dict
    gate_at_reload = []

    async def _reload(event):
        gate_at_reload.append(load_config()["approvals"]["mcp_reload_confirm"])
        return "reloaded"

    runner._execute_mcp_reload = _reload
    runner._request_slash_confirm = AsyncMock(side_effect=AssertionError("asked again"))

    reply = await runner._handle_message(_make_event("/reload mcp always"))

    assert reply == f"reloaded\n\n{t('gateway.reload_mcp.always_followup')}"
    assert gate_at_reload == [True]
    assert load_config()["approvals"]["mcp_reload_confirm"] is False


@pytest.mark.asyncio
async def test_bare_chat_reload_lists_its_subcommands():
    runner = _make_runner()
    result = await runner._handle_message(_make_event("/reload"))
    assert "/reload mcp" in result and "/reload skills" in result


@pytest.mark.parametrize("grant", ["reload", "reload-mcp", "reload_mcp"])
def test_a_member_allowed_reload_answers_the_reload_mcp_confirm(monkeypatch, grant):
    """With slash gating on and ``user_allowed_commands: [reload]`` (or the older ``reload-mcp``), a
    non-admin who may type ``/reload mcp`` may also answer its confirmation."""
    import asyncio

    from tests.gateway.test_approval_answer_slash_gate import ADMIN, MEMBER, _event, _runner
    from approval import slash_confirm

    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
    slash_confirm._pending.clear()
    runner = _runner({"allow_admin_from": [ADMIN], "user_allowed_commands": [grant]})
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


def test_a_typed_answer_settles_an_earlier_reload_mcp_prompt(monkeypatch):
    """``/reload mcp`` asks, then ``/reload mcp now`` reloads: the earlier prompt is gone, so a later bare
    "yes" reloads nothing a second time."""
    import asyncio

    from tests.gateway.test_approval_answer_slash_gate import ADMIN, _event, _runner
    from approval import slash_confirm

    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
    slash_confirm._pending.clear()
    runner = _runner({"allow_admin_from": [ADMIN]})
    runner._read_user_config = dict
    runner._execute_mcp_reload = AsyncMock(return_value="reloaded")
    key = runner._session_key_for_source(_event(ADMIN, "").source)
    try:
        asyncio.run(runner._handle_reload_mcp_command(_event(ADMIN, "/reload mcp")))
        assert slash_confirm.get_pending(key)
        asyncio.run(runner._handle_reload_mcp_command(_event(ADMIN, "/reload mcp now")))
        assert slash_confirm.get_pending(key) is None
        asyncio.run(runner._hm_slash_confirm_reply(_event(ADMIN, "yes"), key))
        runner._execute_mcp_reload.assert_awaited_once()
    finally:
        slash_confirm._pending.clear()


def test_a_reload_skills_grant_does_not_answer_a_reload_mcp_confirm(monkeypatch):
    """The older ``reload-skills`` grant admits ``/reload skills`` only: it answers no MCP reload
    another member opened."""
    import asyncio

    from tests.gateway.test_approval_answer_slash_gate import ADMIN, MEMBER, _event, _runner
    from approval import slash_confirm

    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
    slash_confirm._pending.clear()
    runner = _runner({"allow_admin_from": [ADMIN], "user_allowed_commands": ["reload-skills"]})
    runner._read_user_config = dict
    runner._execute_mcp_reload = AsyncMock(return_value="reloaded")
    key = runner._session_key_for_source(_event(ADMIN, "").source)
    try:
        asyncio.run(runner._handle_reload_mcp_command(_event(ADMIN, "/reload mcp")))
        assert slash_confirm.get_pending(key)
        asyncio.run(runner._hm_slash_confirm_reply(_event(MEMBER, "/approve"), key))
        runner._execute_mcp_reload.assert_not_awaited()
    finally:
        slash_confirm._pending.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True])
@pytest.mark.parametrize("grant, admitted", [
    ("reload", {"mcp", "skills"}), ("reload-mcp", {"mcp"}), ("reload_mcp", {"mcp"}),
    ("reload-skills", {"skills"}), ("/reload_skills", {"skills"})])
async def test_an_older_reload_grant_runs_only_its_own_subcommand(busy, grant, admitted):
    """A ``user_allowed_commands`` list written before the fold still names ``reload-mcp`` /
    ``reload-skills``: each keeps admitting the subcommand it named, and nothing more."""
    from gateway.session import build_session_key
    from tests.gateway.test_slash_access_dispatch import _gated, _make_event as _gated_event, _make_source

    runner = _gated([grant])
    for name in ("_handle_reload_mcp_command", "_handle_reload_skills_command"):
        setattr(runner, name, AsyncMock(return_value=name))
    src = _make_source(user_id="999")
    if busy:
        sk = build_session_key(src)
        runner._running_agents[sk] = MagicMock()
        runner._session_state(sk).turn.started_ts = 0
    for sub in ("mcp", "skills"):
        result = await runner._handle_message(_gated_event(f"/reload {sub}", src))
        if busy:  # /reload is refused mid-run; the access gate answers first
            assert ("⛔" in str(result)) is (sub not in admitted), (grant, sub, result)
        elif sub in admitted:
            assert result == f"_handle_reload_{sub}_command", (grant, sub)
        else:
            assert "⛔" in str(result), (grant, sub)


@pytest.mark.asyncio
async def test_whoami_names_an_older_reload_grant_by_its_invocation():
    from tests.gateway.test_slash_access_dispatch import _gated, _make_event as _gated_event, _make_source

    runner = _gated(["reload-mcp", "reload-skills"])
    whoami = str(await runner._handle_message(_gated_event("/whoami", _make_source(user_id="999"))))
    assert "/reload mcp" in whoami and "/reload skills" in whoami
    assert "/reload-mcp" not in whoami and "/reload-skills" not in whoami


@pytest.mark.asyncio
@pytest.mark.parametrize("grant, sub, denied", [
    ("reload", "mcp", False), ("reload-mcp", "mcp", False), ("reload_skills", "skills", False),
    ("reload-skills", "mcp", True)])
async def test_the_denial_log_records_only_a_refused_reload(caplog, grant, sub, denied):
    """One decision over every key that admits the invocation: an allowed /reload never logs a
    denial for the other key, and a refused one logs it once."""
    import logging

    from tests.gateway.test_slash_access_dispatch import _gated, _make_event as _gated_event, _make_source

    runner = _gated([grant])
    for name in ("_handle_reload_mcp_command", "_handle_reload_skills_command"):
        setattr(runner, name, AsyncMock(return_value=name))
    with caplog.at_level(logging.INFO, logger="gateway.run"):
        await runner._handle_message(_gated_event(f"/reload {sub}", _make_source(user_id="999")))
    denials = [r for r in caplog.records if "denied for" in r.getMessage()]
    assert len(denials) == (1 if denied else 0), [r.getMessage() for r in denials]


@pytest.mark.asyncio
async def test_help_names_the_profiles_own_skills_folder_for_an_older_reload_skills_grant():
    from hermes_constants import display_hermes_home
    from tests.gateway.test_slash_access_dispatch import _gated, _make_event as _gated_event, _make_source

    runner = _gated(["reload-skills"])
    help_text = str(await runner._handle_message(_gated_event("/help", _make_source(user_id="999"))))
    assert f"`/reload skills` -- Re-scan {display_hermes_home()}/skills/" in help_text
    assert "~/.hermes/skills/" not in help_text
