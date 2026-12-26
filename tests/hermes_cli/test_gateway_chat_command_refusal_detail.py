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


def test_chat_view_shows_detail_only_for_unsupported_command():
    from hermes_cli.gateway_chat_view import client_error_text

    hint = '/goal runs in the telegram chat that owns this session, not from this viewer'
    refused = GatewayRPCError(
        'unsupported_command', data={'reason': 'unsupported_command', 'detail': hint})
    assert client_error_text(refused) == hint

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
