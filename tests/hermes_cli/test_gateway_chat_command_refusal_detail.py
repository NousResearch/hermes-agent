"""The classic CLI viewer prints a slash.exec refusal's detail instead of the raw reason code."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from hermes_cli.gateway_client import GatewayRPCError


@pytest.mark.asyncio
async def test_the_owner_hint_is_printed_instead_of_the_bare_refusal(capsys):
    from hermes_cli.gateway_chat_commands import forward

    hint = '/goal runs in the telegram chat that owns this session, not from this viewer'
    view = SimpleNamespace(
        client=SimpleNamespace(rpc=AsyncMock(side_effect=GatewayRPCError(
            'unsupported_command', data={'reason': 'unsupported_command', 'detail': hint}))),
        session_id='s')
    await forward(view, 'goal', 'pause')
    printed = capsys.readouterr().out
    assert hint in printed
    assert 'permission_denied' not in printed
    assert 'Parity table' not in printed


@pytest.mark.asyncio
async def test_unsupported_command_without_detail_keeps_the_parity_text(capsys):
    from hermes_cli.gateway_chat_commands import forward, refusal

    view = SimpleNamespace(
        client=SimpleNamespace(rpc=AsyncMock(side_effect=GatewayRPCError('unsupported_command'))),
        session_id='s')
    await forward(view, 'review', 'the PR as a whole')
    assert refusal('review') in capsys.readouterr().out


@pytest.mark.asyncio
async def test_a_skill_owner_hint_is_printed_for_unsupported_command(capsys):
    from hermes_cli.gateway_chat_commands import forward

    hint = '/probe-skill runs in the telegram chat that owns this session, not from this viewer'
    view = SimpleNamespace(
        client=SimpleNamespace(rpc=AsyncMock(side_effect=GatewayRPCError(
            'unsupported_command',
            data={'reason': 'unsupported_command', 'field': 'session_source', 'detail': hint}))),
        session_id='s')
    await forward(view, 'probe-skill', 'do the thing')
    printed = capsys.readouterr().out
    assert hint in printed
    assert 'Unknown command' not in printed


@pytest.mark.asyncio
async def test_a_non_unsupported_refusal_with_detail_is_not_swallowed():
    from hermes_cli.gateway_chat_commands import forward

    view = SimpleNamespace(
        client=SimpleNamespace(rpc=AsyncMock(side_effect=GatewayRPCError(
            'session_busy', data={'reason': 'session_busy', 'detail': 'wait for the current turn'}))),
        session_id='s')
    with pytest.raises(GatewayRPCError, match='session_busy'):
        await forward(view, 'goal', 'pause')


def test_chat_view_shows_the_detail_of_a_readable_refusal_only():
    from hermes_cli.gateway_chat_view import client_error_text

    hint = '/goal runs in the telegram chat that owns this session, not from this viewer'
    refused = GatewayRPCError(
        'unsupported_command', data={'reason': 'unsupported_command', 'detail': hint})
    assert client_error_text(refused) == hint
    # #160463: a refused /title or /branch name says which chat holds it, not a bare `invalid_title`.
    held = "Title 'Marketplace Watch' is already in use by session holder"
    title = GatewayRPCError('invalid_title', data={'reason': 'invalid_title', 'field': 'title', 'detail': held})
    assert client_error_text(title) == held

    busy = GatewayRPCError(
        'session_busy', data={'reason': 'session_busy', 'detail': 'wait for the current turn'})
    assert client_error_text(busy) == busy
    malformed = GatewayRPCError('unsupported_command', data='not-a-dict')
    assert client_error_text(malformed) is malformed


@pytest.mark.asyncio
async def test_an_unknown_command_without_detail_still_says_unknown(capsys):
    from hermes_cli.gateway_chat_commands import forward

    view = SimpleNamespace(
        client=SimpleNamespace(rpc=AsyncMock(side_effect=GatewayRPCError('unsupported_command'))),
        session_id='s')
    await forward(view, 'not-a-real-command', '')
    assert 'Unknown command: /not-a-real-command' in capsys.readouterr().out


@pytest.mark.parametrize('surface', ['skill', 'plugin', 'setting', 'btw', 'bg'])
def test_the_interactive_cli_prints_the_owner_hint_too(monkeypatch, surface):
    """`hermes --resume` sends a skill, a plugin command, /review, /btw and /bg through its own helpers."""
    import cli as cli_module
    from hermes_cli import gateway_plugin_commands, gateway_setting_commands, gateway_side
    from hermes_cli.cli_commands_mixin import CLICommandsMixin

    hint = '/x runs in the telegram chat that owns this session, not from this viewer'
    printed = []

    def refuse(*_args, **_kwargs):
        raise GatewayRPCError('unsupported_command', data={'reason': 'unsupported_command', 'detail': hint})

    monkeypatch.setattr(cli_module, '_cprint', printed.append)
    monkeypatch.setattr(gateway_side, 'connection_for', lambda _cli: SimpleNamespace(call=refuse, call_tagged=refuse))
    monkeypatch.setattr(gateway_plugin_commands, 'call_unbounded', refuse)
    host = SimpleNamespace(session_id='s', _background_task_counter=0)
    run = {'skill': lambda: gateway_plugin_commands.run_skill(host, '/x', ''),
           'plugin': lambda: gateway_plugin_commands.run(host, 'x', ''),
           'setting': lambda: gateway_setting_commands.run(host, 'review', '/review it'),
           'btw': lambda: CLICommandsMixin._handle_btw_command(host, '/btw hi'),
           'bg': lambda: CLICommandsMixin._handle_background_command(host, '/bg hi')}[surface]
    run()
    assert [line.strip() for line in printed] == [hint]
