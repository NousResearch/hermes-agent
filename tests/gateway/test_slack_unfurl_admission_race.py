"""Slack-generated previews are not new admissions (#159860, #89908, #143602).

Compose the real Slack handler, native admission and SQLite. Only Slack API and
inference are stubbed. The original parks before its first sender-filter await.
"""
import asyncio
import logging
from copy import deepcopy
from logging.handlers import WatchedFileHandler

import pytest

from plugins.platforms.slack import adapter_authorship
from tests.gateway.test_slack_replay_display_name import (
    BOT, DM, TEAM, TS, USER, _rows, _slack_gateway,
)

TEXT = f'<@{BOT}> see https://example.com/report'
CHANGE_TS = '1793821400.000200'
PREVIEW = {'title': 'Report', 'text': 'preview body', 'from_url': 'https://example.com/report',
           'original_url': 'https://example.com/report', 'service_name': 'example.com'}


async def _deliver(adapter, event):
    await adapter._handle_slack_message(event, {'team_id': event.get('team', TEAM)})
    if adapter._background_tasks:
        await asyncio.wait_for(asyncio.gather(*list(adapter._background_tasks)), 10)
    drains = [live.task for live in adapter.gateway_runner.session_authority.sessions.values() if live.task]
    if drains:
        await asyncio.wait_for(asyncio.gather(*drains), 10)


def _original(**fields):
    return {'type': 'message', 'channel': DM, 'channel_type': 'im', 'team': TEAM,
            'user': USER, 'text': TEXT, 'ts': TS, 'client_msg_id': 'fixture', **fields}


def _change(message, *, previous=None, team=TEAM):
    event = {'type': 'message', 'subtype': 'message_changed', 'channel': DM,
             'channel_type': 'im', 'team': team, 'ts': CHANGE_TS,
             'event_ts': CHANGE_TS, 'message': message}
    if previous is not None:
        event['previous_message'] = previous
    return event


@pytest.mark.asyncio
@pytest.mark.parametrize('edited', [False, True], ids=['no-marker', 'current-marker'])
@pytest.mark.parametrize('evict_history', [False, True], ids=['ordinary', 'production-cap'])
async def test_link_unfurl_during_first_await_admits_once(tmp_path, monkeypatch, edited, evict_history):
    runner, adapter, authority, sent, calls = await _slack_gateway(tmp_path, monkeypatch, 'User', 'race')
    entered, release = asyncio.Event(), asyncio.Event()
    drop = adapter._drop_bot_sender
    first_call = True
    admissions = []
    admit = authority.admit_native

    async def record_admission(event):
        admissions.append(event.message_id)
        return await admit(event)

    monkeypatch.setattr(authority, 'admit_native', record_admission)

    async def park_first(event):
        nonlocal first_call
        if first_call:
            first_call = False
            entered.set()
            await release.wait()
        return await drop(event)

    monkeypatch.setattr(adapter, '_drop_bot_sender', park_first)
    original = _original()
    if edited:
        original['edited'] = {'user': USER, 'ts': CHANGE_TS}
    first = asyncio.create_task(adapter._handle_slack_message(original, {'team_id': TEAM}))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        if evict_history:
            assert adapter._PROCESSED_MESSAGE_TS_MAX == 5000
            for i in range(adapter._PROCESSED_MESSAGE_TS_MAX):
                await adapter._handle_slack_message(
                    _original(ts=f'1793821400.{i:06}', subtype='channel_join'), {'team_id': TEAM})
            assert adapter._workspace_event_id(TEAM, TS) not in adapter._message_history
        # No previous_message: the baseline must already exist before prefilter yields.
        await _deliver(adapter, _change({**original, 'attachments': [PREVIEW]}))
        release.set()
        await asyncio.wait_for(first, 5)
        # Drain directly: at full capacity transport dedup has also evicted the original.
        if adapter._background_tasks:
            await asyncio.wait_for(asyncio.gather(*list(adapter._background_tasks)), 10)
        drains = [live.task for live in authority.sessions.values() if live.task]
        if drains:
            await asyncio.wait_for(asyncio.gather(*drains), 10)
        assert admissions == [TS], 'the unfurl must not even attempt a second admission'
        assert len(_rows(authority)) == 1
        assert calls == ['see https://example.com/report']
        assert [text for text in sent if 'home channel' not in text] == ['the answer']
    finally:
        release.set()
        await asyncio.gather(first, return_exceptions=True)
        runner.session_store.close_all_db_handles()
        authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('variant', ['retained_edit', 'no_previous', 'no_previous_retained_edit'])
async def test_unfurl_metadata_after_restart_is_not_admitted(tmp_path, monkeypatch, variant):
    runner, adapter, authority, sent, calls = await _slack_gateway(tmp_path, monkeypatch, 'User', 'cold')
    message = _original(attachments=[PREVIEW])
    previous = _original()
    if variant.endswith('retained_edit'):
        message['edited'] = previous['edited'] = {'user': USER, 'ts': '1793821300.000000'}
    event = _change(message, previous=None if variant.startswith('no_previous') else previous)
    try:
        assert adapter._message_history == {}
        await _deliver(adapter, event)
        assert _rows(authority) == []
        assert calls == []
        assert sent == []
    finally:
        runner.session_store.close_all_db_handles()
        authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('body_change', ['text', 'blocks', 'attachment', 'file'])
@pytest.mark.parametrize('with_previous', [True, False])
async def test_real_body_edit_of_ignored_message_still_routes(tmp_path, monkeypatch, body_change, with_previous):
    runner, adapter, authority, sent, calls = await _slack_gateway(tmp_path, monkeypatch, 'User', 'edit')
    # MPIM requires a mention, so the original is seen but never admitted.
    original = _original(channel='G123', channel_type='mpim', text='see report')
    message = deepcopy(original)
    if body_change == 'text':
        message['text'] = f'<@{BOT}> see report'
    elif body_change == 'blocks':
        message['blocks'] = [{'type': 'rich_text', 'elements': [{'type': 'rich_text_section',
                             'elements': [{'type': 'user', 'user_id': BOT}]}]}]
    elif body_change == 'attachment':
        message['attachments'] = [{'text': 'authored card changed'}]
    else:
        message['files'] = [{'id': 'F_NEW'}]
        message['attachments'] = [PREVIEW]
    # The latter two do not add a mention: let the gate accept the changed body
    # after rejecting the original, isolating signature coverage from mention syntax.
    accepted = False
    if body_change in ('attachment', 'file'):
        async def allow_changed(**kwargs):
            return accepted
        monkeypatch.setattr(adapter, '_channel_gate_allows', allow_changed)
    message['edited'] = {'user': USER, 'ts': CHANGE_TS}
    event = _change(message, previous=original if with_previous else None)
    event.update(channel='G123', channel_type='mpim')
    try:
        await _deliver(adapter, original)
        assert _rows(authority) == []
        accepted = True
        await _deliver(adapter, event)
        assert len(_rows(authority)) == 1
        assert len(calls) == 1
        assert 'the answer' in sent
    finally:
        runner.session_store.close_all_db_handles()
        authority.persistence.close()


@pytest.mark.asyncio
async def test_processed_message_guard_is_workspace_scoped(tmp_path, monkeypatch):
    runner, adapter, authority, _sent, calls = await _slack_gateway(tmp_path, monkeypatch, 'User', 'processed')
    try:
        await _deliver(adapter, _original())
        await _deliver(adapter, _change(_original(team='T_OTHER', edited={'user': USER, 'ts': CHANGE_TS}),
                                        team='T_OTHER'))
        assert len(_rows(authority)) == 2
        assert calls == ['see https://example.com/report', 'see https://example.com/report']
    finally:
        runner.session_store.close_all_db_handles()
        authority.persistence.close()


@pytest.mark.asyncio
async def test_body_baseline_is_workspace_scoped(tmp_path, monkeypatch):
    runner, adapter, authority, _sent, calls = await _slack_gateway(tmp_path, monkeypatch, 'User', 'scope')
    # Both messages use the same ts and body, but the edit belongs to another workspace.
    original = _original(text=TEXT, channel='G123', channel_type='mpim')
    adapter.config.extra['allowed_channels'] = [DM]
    try:
        await _deliver(adapter, original)
        assert calls == []
        message = _original(team='T_OTHER', edited={'user': USER, 'ts': CHANGE_TS})
        await _deliver(adapter, _change(message, team='T_OTHER'))
        assert len(_rows(authority)) == 1
    finally:
        runner.session_store.close_all_db_handles()
        authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['text', 'file_share'])
@pytest.mark.parametrize('marker', ['absent', 'retained'])
async def test_known_body_change_with_preview_still_summons(tmp_path, monkeypatch, kind, marker):
    runner, adapter, authority, sent, calls = await _slack_gateway(tmp_path, monkeypatch, 'User', 'known')
    original = _original(channel='G123', channel_type='mpim', text='see https://example.com/report',
                         attachments=[PREVIEW])
    if marker == 'retained':
        original['edited'] = {'ts': '1793821300.000000', 'user': USER}
    message = {**original, 'text': TEXT}
    if kind == 'file_share':
        message.update(subtype=kind, files=[{'id': 'F_NEW'}])
    try:
        await _deliver(adapter, original)
        assert _rows(authority) == []
        await _deliver(adapter, _change(message))
        assert len(_rows(authority)) == 1
        assert len(calls) == 1
        assert 'the answer' in sent
    finally:
        runner.session_store.close_all_db_handles()
        authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('failure_seam', ['_drop_bot_sender', '_build_message_event'])
@pytest.mark.parametrize('error_type', [RuntimeError, asyncio.CancelledError], ids=['error', 'cancel'])
async def test_failed_edit_itself_can_retry(tmp_path, monkeypatch, failure_seam, error_type):
    runner, adapter, authority, sent, calls = await _slack_gateway(tmp_path, monkeypatch, 'User', 'retry')
    original = _original(channel='G123', channel_type='mpim', text='plain')
    message = {**original, 'text': TEXT, 'edited': {'ts': CHANGE_TS, 'user': USER}}
    change = _change(message, previous=original)
    try:
        await _deliver(adapter, original)
        assert _rows(authority) == []
        with monkeypatch.context() as patcher:
            async def fail(*args, **kwargs):
                raise error_type('transient lookup')
            patcher.setattr(adapter, failure_seam, fail)
            with pytest.raises(error_type, match='transient lookup'):
                await _deliver(adapter, change)
        assert _rows(authority) == []
        assert getattr(adapter, '_active_message_bodies', {}) == {}
        # Only the short-lived transport deduplicator expires, not the body history.
        adapter._dedup = type(adapter._dedup)(ttl_seconds=60)
        await _deliver(adapter, change)
        assert len(_rows(authority)) == 1
        assert calls == ['see https://example.com/report']
        assert 'the answer' in sent
        assert getattr(adapter, '_active_message_bodies', {}) == {}
    finally:
        runner.session_store.close_all_db_handles()
        authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('outcome', ['return', 'error', 'cancel'])
async def test_older_handler_cannot_erase_later_observation(tmp_path, monkeypatch, outcome):
    runner, adapter, authority, _sent, calls = await _slack_gateway(tmp_path, monkeypatch, 'User', 'overlap')
    entered, release = asyncio.Event(), asyncio.Event()
    drop = adapter._drop_bot_sender
    original = _original(channel='G123', channel_type='mpim', text='old body')

    async def park_old(event):
        if event.get('text') == 'old body':
            entered.set()
            await release.wait()
            if outcome == 'error':
                raise RuntimeError('old lookup failed')
        return await drop(event)

    monkeypatch.setattr(adapter, '_drop_bot_sender', park_old)
    first = asyncio.create_task(adapter._handle_slack_message(original, {'team_id': TEAM}))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        # A later ignored body completes while the older handler is still suspended.
        later = {**original, 'text': 'new body'}
        await _deliver(adapter, _change(later, previous=original))
        if outcome == 'cancel':
            first.cancel()
        release.set()
        result = await asyncio.gather(first, return_exceptions=True)
        if outcome == 'error':
            assert isinstance(result[0], RuntimeError)
        elif outcome == 'cancel':
            assert isinstance(result[0], asyncio.CancelledError)
        else:
            assert result == [None]
        # A distinct delivery and current marker defeat transport dedup and the cold heuristic.
        preview_ts = '1793821400.000300'
        preview = {**later, 'attachments': [PREVIEW], 'edited': {'ts': preview_ts, 'user': USER}}
        preview_event = {**_change(preview), 'ts': preview_ts, 'event_ts': preview_ts}
        with monkeypatch.context() as patcher:
            async def fail_if_reentered(*args):
                raise AssertionError('later body baseline was erased')
            patcher.setattr(adapter, '_drop_bot_sender', fail_if_reentered)
            await _deliver(adapter, preview_event)
        assert _rows(authority) == []
        assert calls == []
        assert getattr(adapter, '_active_message_bodies', {}) == {}
    finally:
        release.set()
        await asyncio.gather(first, return_exceptions=True)
        runner.session_store.close_all_db_handles()
        authority.persistence.close()


@pytest.mark.asyncio
async def test_cold_preview_with_current_marker_remains_routable(tmp_path, monkeypatch):
    runner, adapter, authority, sent, calls = await _slack_gateway(tmp_path, monkeypatch, 'User', 'ambiguous')
    try:
        await _deliver(adapter, _change(_original(attachments=[PREVIEW], edited={'ts': CHANGE_TS, 'user': USER})))
        assert len(_rows(authority)) == 1
        assert len(calls) == 1
        assert 'the answer' in sent
    finally:
        runner.session_store.close_all_db_handles()
        authority.persistence.close()


@pytest.mark.asyncio
async def test_failed_handler_leaves_other_active_body_protected(tmp_path, monkeypatch):
    runner, adapter, authority, sent, calls = await _slack_gateway(tmp_path, monkeypatch, 'User', 'active')
    entered_old, entered_new = asyncio.Event(), asyncio.Event()
    release_old, release_new = asyncio.Event(), asyncio.Event()
    drop = adapter._drop_bot_sender
    original = _original(channel='G123', channel_type='mpim', text='old body')
    message = {**original, 'text': TEXT}
    new_calls = 0

    async def park(event):
        nonlocal new_calls
        if event.get('text') == 'old body':
            entered_old.set()
            await release_old.wait()
            raise RuntimeError('old lookup failed')
        if event.get('text') == TEXT and event.get('subtype') != 'channel_join':
            new_calls += 1
            if new_calls == 1:
                entered_new.set()
                await release_new.wait()
        return await drop(event)

    monkeypatch.setattr(adapter, '_drop_bot_sender', park)
    adapter._PROCESSED_MESSAGE_TS_MAX = 2  # Additional fast overlap case; full-cap test stays above.
    first = asyncio.create_task(adapter._handle_slack_message(original, {'team_id': TEAM}))
    second = None
    try:
        await asyncio.wait_for(entered_old.wait(), 5)
        second = asyncio.create_task(adapter._handle_slack_message(_change(message, previous=original), {'team_id': TEAM}))
        await asyncio.wait_for(entered_new.wait(), 5)
        for i in range(2):
            await _deliver(adapter, _original(ts=f'1793821400.{i:06}', subtype='channel_join'))
        release_old.set()
        with pytest.raises(RuntimeError, match='old lookup failed'):
            await first
        preview_ts = '1793821400.000300'
        preview = {**message, 'attachments': [PREVIEW], 'edited': {'ts': preview_ts, 'user': USER}}
        preview_event = {**_change(preview), 'ts': preview_ts, 'event_ts': preview_ts}
        # Failure must remove only the old registration, not the suspended edit's protection.
        await _deliver(adapter, preview_event)
        assert new_calls == 1
        release_new.set()
        await asyncio.wait_for(second, 5)
        if adapter._background_tasks:
            await asyncio.wait_for(asyncio.gather(*list(adapter._background_tasks)), 10)
        drains = [live.task for live in authority.sessions.values() if live.task]
        if drains:
            await asyncio.wait_for(asyncio.gather(*drains), 10)
        assert len(_rows(authority)) == 1
        assert calls == ['see https://example.com/report']
        assert [text for text in sent if 'home channel' not in text] == ['the answer']
        assert getattr(adapter, '_active_message_bodies', {}) == {}
    finally:
        release_old.set()
        release_new.set()
        await asyncio.gather(*[task for task in (first, second) if task], return_exceptions=True)
        runner.session_store.close_all_db_handles()
        authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('pressure', [0, 5000], ids=['no-pressure', 'production-cap'])
async def test_later_completed_revision_survives_old_handler(tmp_path, monkeypatch, pressure):
    runner, adapter, authority, _sent, calls = await _slack_gateway(tmp_path, monkeypatch, 'User', 'sequence')
    entered, release = asyncio.Event(), asyncio.Event()
    original = _original(channel='G123', channel_type='mpim')

    async def park_and_drop(event):
        if event is original:
            entered.set()
            await release.wait()
            return True
        return False

    monkeypatch.setattr(adapter, '_drop_bot_sender', park_and_drop)
    first = asyncio.create_task(adapter._handle_slack_message(original, {'team_id': TEAM}))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        later = {**original, 'text': 'ordinary text'}
        await _deliver(adapter, _change(later, previous=original))
        assert adapter._PROCESSED_MESSAGE_TS_MAX == 5000
        for i in range(pressure):
            await _deliver(adapter, _original(ts=f'1800000000.{i:06}', subtype='channel_join'))
        release.set()
        await asyncio.wait_for(first, 5)
        revision = {**_change(dict(original), previous=later),
                    'ts': '1800000100.000100', 'event_ts': '1800000100.000100'}
        await _deliver(adapter, revision)
        assert len(_rows(authority)) == 1, 'real mention re-added after two ignored versions was lost'
        assert calls == ['see https://example.com/report']
    finally:
        release.set()
        await asyncio.gather(first, return_exceptions=True)
        runner.session_store.close_all_db_handles()
        authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('first_exit', ['original', 'edit'])
@pytest.mark.parametrize('successful', [None, 'original', 'edit'], ids=['both-fail', 'original-succeeds', 'edit-succeeds'])
async def test_overlapping_claims_preserve_only_success(tmp_path, monkeypatch, first_exit, successful):
    runner, adapter, authority, sent, calls = await _slack_gateway(tmp_path, monkeypatch, 'User', 'claims')
    admissions = []
    admit = authority.admit_native

    async def record_admission(event):
        admissions.append(event.message_id)
        return await admit(event)

    monkeypatch.setattr(authority, 'admit_native', record_admission)
    entered, release = asyncio.Event(), asyncio.Event()
    built = {name: asyncio.Event() for name in ('original', 'edit')}
    finish = {name: asyncio.Event() for name in built}
    original = _original()
    change = _change({**original, 'text': TEXT + ' changed'}, previous=original)
    build = adapter._build_message_event
    tasks = {}

    async def park_original(event):
        if event is original:
            entered.set()
            await release.wait()
        return False

    async def build_or_fail(event, **kwargs):
        name = 'original' if event is original else 'edit'
        built[name].set()
        await finish[name].wait()
        if name != successful:
            raise RuntimeError('transient construction')
        return await build(event, **kwargs)

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(adapter, '_drop_bot_sender', park_original)
            patcher.setattr(adapter, '_build_message_event', build_or_fail)
            tasks['original'] = asyncio.create_task(adapter._handle_slack_message(original, {'team_id': TEAM}))
            await asyncio.wait_for(entered.wait(), 5)
            tasks['edit'] = asyncio.create_task(adapter._handle_slack_message(change, {'team_id': TEAM}))
            # The edit claims first; the original then reaches its own post-filter claim.
            await asyncio.wait_for(built['edit'].wait(), 5)
            release.set()
            await asyncio.wait_for(built['original'].wait(), 5)
            for name in (first_exit, 'edit' if first_exit == 'original' else 'original'):
                finish[name].set()
                if name == successful:
                    await asyncio.wait_for(tasks[name], 5)
                else:
                    with pytest.raises(RuntimeError, match='transient construction'):
                        await asyncio.wait_for(tasks[name], 5)
        assert not getattr(adapter, '_active_message_bodies', {})
        if successful is None:
            assert _rows(authority) == []
        # Expire only transport dedup, so a failed claim or body can still break retry.
        adapter._dedup = type(adapter._dedup)(ttl_seconds=60)
        # A successful sibling must suppress even a different edit, not just an equal body.
        retry = change if successful is None else _change({**original, 'text': TEXT + ' later again'})
        await _deliver(adapter, retry)
        assert admissions == [TS], 'a successful sibling must suppress before native admission'
        assert len(_rows(authority)) == 1, 'failed holds must release; a successful sibling must remain committed'
        expected = 'see https://example.com/report' + (' changed' if successful != 'original' else '')
        assert calls == [expected]
        assert [text for text in sent if 'home channel' not in text] == ['the answer']
    finally:
        release.set()
        for gate in finish.values():
            gate.set()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
        runner.session_store.close_all_db_handles()
        authority.persistence.close()


@pytest.mark.asyncio
async def test_suspended_ownership_retires_on_cancellation(tmp_path, monkeypatch):
    runner, adapter, authority, _sent, _calls = await _slack_gateway(tmp_path, monkeypatch, 'User', 'parked')
    entered, never = asyncio.Event(), asyncio.Event()
    count = 0

    async def park(event):
        nonlocal count
        count += 1
        if count == 24:
            entered.set()
        await never.wait()

    monkeypatch.setattr(adapter, '_drop_bot_sender', park)
    adapter._PROCESSED_MESSAGE_TS_MAX = 2
    tasks = [asyncio.create_task(adapter._handle_slack_message(
        _original(ts=f'1800000000.{i:06}'), {'team_id': TEAM})) for i in range(24)]
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert len(adapter._active_message_bodies) == 24
    finally:
        for task in tasks:
            task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        assert all(isinstance(result, asyncio.CancelledError) for result in results)
        assert not adapter._active_message_bodies
        assert not adapter._message_history
        runner.session_store.close_all_db_handles()
        authority.persistence.close()


@pytest.mark.asyncio
async def test_digest_failure_publishes_no_registration(tmp_path, monkeypatch):
    runner, adapter, authority, _sent, calls = await _slack_gateway(tmp_path, monkeypatch, 'User', 'digest')
    try:
        with monkeypatch.context() as patcher:
            def fail(event):
                raise RuntimeError('digest construction failed')
            patcher.setattr(adapter_authorship, 'message_body_digest', fail)
            with pytest.raises(RuntimeError, match='digest construction failed'):
                await _deliver(adapter, _original())
        assert not adapter._active_message_bodies
        assert not adapter._message_history
        adapter._dedup = type(adapter._dedup)(ttl_seconds=60)
        await _deliver(adapter, _original())
        assert len(_rows(authority)) == 1
        assert calls == ['see https://example.com/report']
    finally:
        runner.session_store.close_all_db_handles()
        authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('pressure', [0, 5000], ids=['no-pressure', 'production-cap'])
async def test_answered_edit_after_ignored_traffic(tmp_path, monkeypatch, pressure):
    runner, adapter, authority, sent, calls = await _slack_gateway(tmp_path, monkeypatch, 'User', 'answered')
    admissions = []
    admit = authority.admit_native

    async def record_admission(event):
        admissions.append(event.message_id)
        return await admit(event)

    monkeypatch.setattr(authority, 'admit_native', record_admission)
    original = _original()
    try:
        await _deliver(adapter, original)
        assert admissions == [TS]
        assert len(_rows(authority)) == 1
        assert 'the answer' in sent
        before = list(sent)
        assert adapter._PROCESSED_MESSAGE_TS_MAX == 5000
        for i in range(pressure):
            await _deliver(adapter, _original(ts=f'1800000000.{i:06}', subtype='channel_join'))
        await _deliver(adapter, _change({**original, 'text': TEXT + ' changed'}, previous=original))
        assert admissions == [TS], 'an answered edit must not attempt native admission'
        assert sent == before, 'an answered edit must not send a conflict reply'
        assert len(_rows(authority)) == 1
        assert calls == ['see https://example.com/report']
    finally:
        runner.session_store.close_all_db_handles()
        authority.persistence.close()


@pytest.mark.asyncio
async def test_failed_claim_with_throwing_log_filter(tmp_path, monkeypatch):
    runner, adapter, authority, _sent, _calls = await _slack_gateway(tmp_path, monkeypatch, 'User', 'logging')
    original_error = RuntimeError('construction failed')

    async def fail(*args, **kwargs):
        raise original_error

    monkeypatch.setattr(adapter, '_build_message_event', fail)
    logger = logging.getLogger(adapter_authorship.__name__)
    folder = tmp_path / 'logdir'
    folder.mkdir()
    handler = WatchedFileHandler(folder / 'adapter.log')
    folder.rename(tmp_path / 'old-logdir')
    folder.touch()

    def require_context(record):
        return bool(record.workspace_id)

    handler.addFilter(require_context)
    monkeypatch.setattr(logger, 'disabled', False)
    old_level, old_disable = logger.level, logger.manager.disable
    logging.disable(logging.NOTSET)
    logger.setLevel(logging.WARNING)
    assert logger.isEnabledFor(logging.WARNING)
    logger.addHandler(handler)
    try:
        with pytest.raises((RuntimeError, OSError, AttributeError)) as caught:
            await _deliver(adapter, _original())
        assert not getattr(adapter, '_active_message_bodies', {}), 'last failed owner must retire its record'
        assert caught.value is original_error, 'diagnostics must not replace the construction error'
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(old_level)
        logging.disable(old_disable)
        runner.session_store.close_all_db_handles()
        authority.persistence.close()
