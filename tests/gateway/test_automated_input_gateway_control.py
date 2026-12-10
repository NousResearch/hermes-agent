"""Text a non-human producer hands the gateway is conversation text, never a gateway command.

A message a plugin sends into a session and a webhook's rendered prompt can carry text an outside
party wrote; a leading ``/`` there is admitted and reaches the agent as text when the committed row
executes: it never runs a slash command (``/new``, ``/approvals off``) and is never refused as one.
Each test drives the real producer into the real FIFO and restores the committed row the way
``execute_admission`` does.
"""
from dataclasses import asdict

import pytest

from gateway.session_envelope import restore_native
from tests.gateway.test_automation_notification_category import _authority, _native_owner


async def _plugin_row(authority, runner, adapter, source, route, session_id):
    assert await runner._admit_plugin_injection(adapter, source, session_key=route, session_id=session_id,
                                                content='/new', plugin_id='relay') is True
    owner = authority.logical_owner(session_id)
    rows = authority.persistence.admissions.list(session_id=owner, pending_only=False)
    return next(asdict(row) for row in rows if row.payload['text'] == '/new')


@pytest.mark.asyncio
async def test_plugin_sent_slash_text_restores_as_text_on_a_chat_route(tmp_path, monkeypatch):
    runner, authority, adapter, source, metadata = await _native_owner(tmp_path, monkeypatch, 'human-1')
    try:
        row = await _plugin_row(authority, runner, adapter, source, metadata['gateway_session_key'],
                                metadata['gateway_session_id'])
        executed = restore_native(row['payload'], runner)
        assert executed.internal and executed.text == '/new'
        assert executed.get_command() is None
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_plugin_sent_slash_text_restores_as_text_on_a_local_session(tmp_path, monkeypatch):
    from gateway.session_automation import restore_local_automation
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    runner, authority = await _authority(tmp_path, monkeypatch)
    try:
        viewer = SessionActor('test-owner', 'default', frozenset(
            {'session:create', 'session:submit', 'session:read'}), 'viewer')
        ref = create_local_session(authority, viewer, dict(request_id='gui', source='gui', model='fixture',
                                                           toolsets=[]))
        live = authority.sessions[ref.session_id]
        entry = runner.session_store.lookup_by_session_key(live.route)
        row = await _plugin_row(authority, runner, runner._adapter_for_source(live.source), live.source,
                                live.route, entry.session_id)
        executed = restore_local_automation(authority, ref, row)
        assert executed.internal and executed.text == '/new'
        assert executed.get_command() is None
    finally:
        runner.session_store.close_all_db_handles()
