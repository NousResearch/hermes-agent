"""Tests for lazy forum command registration in TelegramAdapter."""

import asyncio
import contextlib
import logging
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform, PlatformConfig


def _make_test_adapter():
    """Build a TelegramAdapter without running __init__."""
    from plugins.platforms.telegram.adapter import TelegramAdapter

    adapter = object.__new__(TelegramAdapter)
    adapter.platform = Platform.TELEGRAM
    adapter.config = PlatformConfig(enabled=True, token="***", extra={})
    # ``name`` is a property derived from platform.value.title()
    adapter._bot = MagicMock()
    adapter._bot.set_my_commands = AsyncMock()
    adapter._forum_command_registered = set()
    adapter._forum_lock = asyncio.Lock()
    return adapter


def _forum_message(chat_id=-100, is_forum=True):
    return SimpleNamespace(
        chat=SimpleNamespace(id=chat_id, is_forum=is_forum),
    )


@pytest.mark.asyncio
async def test_ensure_forum_commands_registers_once():
    adapter = _make_test_adapter()
    msg = _forum_message(chat_id=-123, is_forum=True)

    with patch("hermes_cli.commands_platforms.telegram_menu_commands") as mock_menu:
        mock_menu.return_value = ([("new", "Start new session"), ("help", "Show help")], 0)
        with patch("telegram.BotCommand") as MockBotCommand:
            instances = []

            def _make_cmd(name, desc):
                cmd = MagicMock()
                cmd.name = name
                cmd.description = desc
                instances.append(cmd)
                return cmd

            MockBotCommand.side_effect = _make_cmd
            with patch("telegram.BotCommandScopeChat") as MockScope:
                # Track the chat_id passed to the BotCommandScopeChat constructor
                # so the assertions below see an int instead of a bare MagicMock.
                def _make_scope(chat_id):
                    s = MagicMock()
                    s.chat_id = chat_id
                    return s
                MockScope.side_effect = _make_scope
                await adapter._ensure_forum_commands(msg)

    assert -123 in adapter._forum_command_registered
    adapter._bot.set_my_commands.assert_awaited_once()
    _args, kwargs = adapter._bot.set_my_commands.call_args
    assert kwargs["scope"] is not None
    assert isinstance(kwargs["scope"].chat_id, int)
    assert kwargs["scope"].chat_id == -123


@pytest.mark.asyncio
async def test_ensure_forum_commands_race_safety():
    """Two concurrent coroutines must not double-register the same chat."""
    adapter = _make_test_adapter()
    msg = _forum_message(chat_id=-789, is_forum=True)

    with patch("hermes_cli.commands_platforms.telegram_menu_commands") as mock_menu:
        mock_menu.return_value = ([("new", "Start new session")], 0)
        with patch("telegram.BotCommand"):
            with patch("telegram.BotCommandScopeChat"):
                coro1 = adapter._ensure_forum_commands(msg)
                coro2 = adapter._ensure_forum_commands(msg)
                await asyncio.gather(coro1, coro2)

    # The lock should make this exactly 1 call, not 2.
    assert adapter._bot.set_my_commands.await_count == 1


async def _menu_build_leaves_loop_free(adapter, run_site):
    """Drive ``run_site`` while the menu builder blocks; return whether the loop kept ticking."""
    scan_started = threading.Event()
    loop_ticked = threading.Event()

    def _blocking_menu(*, max_commands):
        scan_started.set()
        return ([("help", "Show help")], 0) if loop_ticked.wait(timeout=1) else ([], 0)

    with patch("hermes_cli.commands_platforms.telegram_menu_commands", _blocking_menu), \
            patch("hermes_cli.commands_platforms.telegram_menu_max_commands", lambda: 60), \
            patch("telegram.BotCommand", lambda c, d: SimpleNamespace(command=c, description=d)), \
            patch("telegram.BotCommandScopeChat", lambda chat_id: SimpleNamespace(chat_id=chat_id)):
        task = asyncio.create_task(run_site())
        await asyncio.to_thread(scan_started.wait, 1)
        # This line only runs while the builder is still inside the wait if the loop is free.
        loop_ticked.set()
        await task
    return all(
        [c.command for c in call.args[0]] == ["help"] for call in adapter._bot.set_my_commands.await_args_list
    ) and adapter._bot.set_my_commands.await_count > 0


@pytest.mark.asyncio
async def test_command_menu_skill_scan_runs_off_the_event_loop():
    """A slow skill scan (#110707) must not block the gateway loop from either menu site:
    post-connect registration and lazy forum registration on an inbound message."""
    adapter = _make_test_adapter()
    assert await _menu_build_leaves_loop_free(adapter, adapter._register_command_menu)
    adapter = _make_test_adapter()
    forum_msg = _forum_message(chat_id=-123, is_forum=True)
    assert await _menu_build_leaves_loop_free(adapter, lambda: adapter._ensure_forum_commands(forum_msg))


def _set_my_commands_recording(calls, fail_scope=None, fail_times=0):
    """``set_my_commands`` stand-in that records scope names; the named scope fails its first
    ``fail_times`` calls. Scope classes are patched to named stand-ins because under the
    conftest telegram mock their real counterparts render as plain MagicMocks."""

    async def _call(_commands, scope=None):
        name = type(scope).__name__
        calls.append(name)
        if fail_scope and name == fail_scope and calls.count(name) <= fail_times:
            raise RuntimeError("transient Bot API error")

    return _call


def _register_command_menu_patches():
    """The common patch set for ``_register_command_menu`` tests; ``patch.multiple`` fakes the
    three scope classes in one context manager."""
    return [
        patch("hermes_cli.commands_platforms.telegram_menu_commands",
              lambda *, max_commands: ([("help", "Show help")], 0)),
        patch("hermes_cli.commands_platforms.telegram_menu_max_commands", lambda: 60),
        patch("telegram.BotCommand", lambda c, d: SimpleNamespace(command=c, description=d)),
        patch.multiple("telegram",
                       **{name: type(name, (), {}) for name in (
                           "BotCommandScopeDefault", "BotCommandScopeAllPrivateChats",
                           "BotCommandScopeAllGroupChats")}),
        # create=True: the delay constant may not exist yet, and its absence must not be
        # what fails the test (the negative reproduction is about the call count).
        patch("plugins.platforms.telegram.adapter._COMMAND_MENU_RETRY_DELAY_SECONDS", 0, create=True),
    ]


@pytest.mark.asyncio
async def test_register_command_menu_retries_transient_scope_failure(caplog):
    """A scope that fails once is retried exactly once and stays unlogged as a final failure;
    the remaining scopes still register."""
    adapter = _make_test_adapter()
    calls = []
    adapter._bot.set_my_commands = AsyncMock(
        side_effect=_set_my_commands_recording(calls, fail_scope="BotCommandScopeDefault", fail_times=1))

    with contextlib.ExitStack() as stack:
        for cm in _register_command_menu_patches():
            stack.enter_context(cm)
        stack.enter_context(caplog.at_level(logging.INFO))
        await adapter._register_command_menu()

    assert calls == ["BotCommandScopeDefault", "BotCommandScopeDefault",
                     "BotCommandScopeAllPrivateChats", "BotCommandScopeAllGroupChats"]
    assert not [r for r in caplog.records if "FAILED for scope BotCommandScopeDefault" in r.getMessage()]
    assert any("retrying once" in r.getMessage() and "BotCommandScopeDefault" in r.getMessage()
               for r in caplog.records)


@pytest.mark.asyncio
async def test_register_command_menu_persistent_failure_warns_once_and_continues(caplog):
    """A scope that fails both attempts keeps today's single FAILED warning and the loop
    moves on to the next scope."""
    adapter = _make_test_adapter()
    calls = []
    adapter._bot.set_my_commands = AsyncMock(
        side_effect=_set_my_commands_recording(calls, fail_scope="BotCommandScopeDefault", fail_times=2))

    with contextlib.ExitStack() as stack:
        for cm in _register_command_menu_patches():
            stack.enter_context(cm)
        stack.enter_context(caplog.at_level(logging.INFO))
        await adapter._register_command_menu()

    assert calls == ["BotCommandScopeDefault", "BotCommandScopeDefault",
                     "BotCommandScopeAllPrivateChats", "BotCommandScopeAllGroupChats"]
    failed = [r for r in caplog.records if "FAILED for scope BotCommandScopeDefault" in r.getMessage()]
    assert len(failed) == 1
    ok_after = [r for r in caplog.records if "OK for scope BotCommandScopeAllGroupChats" in r.getMessage()]
    assert len(ok_after) == 1


@pytest.mark.asyncio
async def test_register_command_menu_success_is_one_call_per_scope(caplog):
    """Without failures the behaviour is unchanged: one call per scope, no retry, no warning."""
    adapter = _make_test_adapter()
    calls = []
    adapter._bot.set_my_commands = AsyncMock(side_effect=_set_my_commands_recording(calls))

    with contextlib.ExitStack() as stack:
        for cm in _register_command_menu_patches():
            stack.enter_context(cm)
        stack.enter_context(caplog.at_level(logging.INFO))
        await adapter._register_command_menu()

    assert adapter._bot.set_my_commands.await_count == 3
    assert calls == ["BotCommandScopeDefault", "BotCommandScopeAllPrivateChats", "BotCommandScopeAllGroupChats"]
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
