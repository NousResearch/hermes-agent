"""Slack DM startup recovery preserves the lost-turn fence and delivers its escape notice.

Real SQLite, fresh GatewayRunner/SlackAdapter instances and two owner epochs. Only Slack's
client and inference are replaced. Legacy viewer input and a missing startup adapter must not
prevent the first new DM from getting the one actionable notice or explicit Discard from
releasing its saved followers. No automatic replay of ambiguous work.
"""
import asyncio
import logging

import pytest

from tests.gateway.test_slack_replay_display_name import (
    DM, TEAM, USER, _deliver, _slack_gateway,
)


async def _gateway(home, monkeypatch, instance, *, thread=None):
    from plugins.platforms.slack.adapter import SlackAdapter

    runner, adapter, authority, _sent, calls = await _slack_gateway(home, monkeypatch, 'Fixture', instance)
    adapter.config.extra.update(reply_in_thread=thread is not None, dm_top_level_threads_as_sessions=False)
    # Keep the real adapter's formatting, reply placement, retries and final-delivery ledger.
    monkeypatch.setattr(adapter, 'send', SlackAdapter.send.__get__(adapter))
    wire = []

    async def post(**kwargs):
        wire.append(kwargs)
        return {'ok': True, 'ts': str(len(wire)) + '.000001'}

    assert adapter._app is not None
    client = adapter._app.client
    client.chat_postMessage.side_effect = post
    return runner, adapter, authority, wire, calls


async def _seed_lost_turn(runner, adapter, authority, *, legacy, thread):
    from gateway.session_contract import SessionActor, Submission
    from gateway.platforms.event import MessageEvent
    from gateway.session_ingress_context import native_callback
    from hermes_constants import get_hermes_home

    authority._schedule = lambda ref: None  # owner disappears after its claim, before settlement
    source = adapter.build_source(chat_id=DM, chat_type='dm', user_id=USER,
                                  scope_id=TEAM, thread_id=thread)
    ref = authority.register(source)
    if legacy:
        actor = SessionActor(USER, authority.profile_id, frozenset({'session:submit'}), 'fixture')
        receipt = await authority.submit(actor, Submission('lost', ref, {'text': 'LOST_ACTION'}, 'queue'))
    else:
        event = MessageEvent(text='LOST_ACTION', source=source, message_id='100.000001')
        with native_callback(runner, event, get_hermes_home()):
            receipt = await authority.admit_native(event)
    claimed = authority.persistence.admissions.claim(epoch=authority.epoch, session_id=ref.session_id)
    assert claimed.admission_id == receipt.admission_id and claimed.status == 'started'
    return receipt, claimed


@pytest.mark.asyncio
@pytest.mark.parametrize('startup', ['native', 'no-native-envelope', 'adapter-unavailable'])
@pytest.mark.parametrize('thread', [None, '100.000000'], ids=['flat-dm', 'threaded-dm'])
async def test_first_dm_after_restart_gets_one_notice_and_discard_releases_saved_followers(
        tmp_path, monkeypatch, startup, thread):
    from gateway.config import Platform
    from gateway.run_runtime import recover_profile_native_sessions

    runner, adapter, first, _wire, _calls = await _gateway(tmp_path, monkeypatch, 'before', thread=thread)
    receipt, claimed = await _seed_lost_turn(
        runner, adapter, first, legacy=startup == 'no-native-envelope', thread=thread)
    sid = receipt.ref.session_id
    runner.session_store.close_all_db_handles()
    first.persistence.close()

    runner, adapter, second, wire, calls = await _gateway(tmp_path, monkeypatch, 'after', thread=thread)
    try:
        assert second.persistence.admissions.get(admission_id=claimed.admission_id).status == 'unknown'
        if startup == 'adapter-unavailable':
            runner.adapters = {}  # startup cannot carry the restored route yet
        outcome = await recover_profile_native_sessions(runner, second)
        expected = 'unknown_execution' if startup == 'native' else 'not_found'
        assert outcome == {sid: expected}, outcome
        assert (sid in second.sessions) is (startup == 'native')
        runner.adapters = {Platform.SLACK: adapter}

        async def message(text, ts):
            event = {'type': 'message', 'channel': DM, 'channel_type': 'im', 'team': TEAM,
                     'user': USER, 'text': text, 'ts': ts, 'event_ts': ts}
            if thread:
                event['thread_ts'] = thread
            await _deliver(adapter, event)

        await message('SAVED_ONE', '101.000001')
        assert len([row for row in wire if 'This conversation is paused' in row['text']]) == 1, wire
        await message('SAVED_TWO', '102.000001')
        notices = [row for row in wire if 'This conversation is paused' in row['text']]
        assert len(notices) == 1, wire
        assert '/hermes discard' in notices[0]['text'] and '/reset' in notices[0]['text']
        assert notices[0]['channel'] == DM
        assert notices[0].get('thread_ts') == thread
        rows = second.persistence.admissions.list(session_id=sid, pending_only=False)
        assert [row.status for row in rows] == ['unknown', 'queued', 'queued']
        assert calls == [], 'neither the lost action nor its saved followers may run without Discard'

        # Slack's umbrella command translates to /discard; typed commands enter that same handler.
        await message('/discard', '103.000001')
        if second.sessions[sid].task:
            await asyncio.wait_for(second.sessions[sid].task, 10)
        rows = second.persistence.admissions.list(session_id=sid, pending_only=False)
        assert (rows[0].status, rows[0].outcome) == ('terminal', 'interrupted')
        assert all(row.status == 'terminal' for row in rows)
        assert len(calls) == 2 and 'SAVED_ONE' in calls[0] and 'SAVED_TWO' in calls[1], calls
        assert all('LOST_ACTION' not in call for call in calls)
        await message('/discard', '104.000001')
        assert len(calls) == 2, 'repeating Discard must not repeat any saved side effects'
        assert len([row for row in wire if 'This conversation is paused' in row['text']]) == 1
        print({'startup': startup, 'thread': thread, 'verdict': outcome[sid],
               'notices': len(notices), 'lost_status': rows[0].status, 'follower_calls': len(calls)})
    finally:
        runner.session_store.close_all_db_handles()
        second.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('legacy', [False, True], ids=['native', 'no-native-envelope'])
async def test_boot_warns_about_unresolved_interactive_input_before_routes_or_adapters_exist(
        tmp_path, monkeypatch, caplog, legacy):
    from gateway.session_authority import initialize_session_authority

    runner, adapter, first, _wire, _calls = await _gateway(tmp_path, monkeypatch, 'before')
    receipt, claimed = await _seed_lost_turn(runner, adapter, first, legacy=legacy, thread=None)
    try:
        caplog.clear()
        runner.adapters = {}  # no transport or native recovery pass is needed for this warning
        with caplog.at_level(logging.WARNING):
            second = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='after')
        assert receipt.ref.session_id not in second.sessions
        warnings = [record.getMessage() for record in caplog.records
                    if record.levelno >= logging.WARNING and 'unknown_execution' in record.getMessage()]
        assert len(warnings) == 1, caplog.text
        assert receipt.ref.session_id in warnings[0] and claimed.admission_id in warnings[0]
        assert '/discard' in warnings[0] and 'not replayed' in warnings[0]
        assert 'LOST_ACTION' not in caplog.text
        assert second.persistence.admissions.get(admission_id=claimed.admission_id).status == 'unknown'
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_failed_pause_notice_is_redelivered_without_replaying_the_lost_turn(tmp_path, monkeypatch):
    from gateway.config import Platform
    from gateway.run_runtime import recover_profile_native_sessions

    runner, adapter, first, _wire, _calls = await _gateway(tmp_path, monkeypatch, 'before')
    receipt, claimed = await _seed_lost_turn(runner, adapter, first, legacy=True, thread=None)
    runner.session_store.close_all_db_handles()
    first.persistence.close()
    runner, adapter, second, wire, calls = await _gateway(tmp_path, monkeypatch, 'after')
    assert adapter._app is not None
    client = adapter._app.client
    post = client.chat_postMessage.side_effect
    attempts = []

    async def unavailable(**kwargs):
        if 'This conversation is paused' in kwargs['text']:
            attempts.append(kwargs)
            raise RuntimeError('send_path_degraded')
        return await post(**kwargs)

    client.chat_postMessage.side_effect = unavailable
    try:
        assert await recover_profile_native_sessions(runner, second) == {receipt.ref.session_id: 'not_found'}
        for ts in ('101.000001', '102.000001'):
            await _deliver(adapter, {'type': 'message', 'channel': DM, 'channel_type': 'im', 'team': TEAM,
                                    'user': USER, 'text': 'SAVED', 'ts': ts, 'event_ts': ts})
        assert attempts, 'the pause notice must have reached the real Slack send path'
        assert not [row for row in wire if 'This conversation is paused' in row['text']]
        assert calls == []
        # The in-memory one-shot flag is already consumed, but the normal final-delivery ledger
        # still owes the notice. The real runtime reconnect sweep delivers it without inference.
        client.chat_postMessage.side_effect = post
        assert await runner._redeliver_failed_obligations_for_platform(Platform.SLACK) == 1
        notices = [row for row in wire if 'This conversation is paused' in row['text']]
        assert len(notices) == 1 and '/hermes discard' in notices[0]['text']
        assert await runner._redeliver_failed_obligations_for_platform(Platform.SLACK) == 0
        assert calls == []
        rows = second.persistence.admissions.list(session_id=receipt.ref.session_id, pending_only=False)
        assert [row.status for row in rows] == ['unknown', 'queued', 'queued']
        assert rows[0].admission_id == claimed.admission_id
        print({'failed_notice_attempts': len(attempts), 'recovered_notice_sends': len(notices),
               'model_calls': len(calls), 'lost_status': rows[0].status})
    finally:
        runner.session_store.close_all_db_handles()
        second.persistence.close()
