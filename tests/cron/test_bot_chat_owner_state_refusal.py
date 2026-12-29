"""A cron Bot Chat delivery the authority refuses for its own state (a drain for restart or update,
compression busy, a full FIFO) committed nothing under its delivery id. It is parked and a later
tick admits it exactly once; it is never booked as a failed delivery, which dropped the page for
good (#141890). Real authority and JSON-RPC dispatch with the client's error mapping; only the
socket is skipped."""
import asyncio
import json

import pytest
import pytest_asyncio

from tests.gateway.test_bot_receipt_refusal import _refuse, _rpc_connection

pytest_plugins = ['tests.gateway.test_session_bot_retry']


@pytest_asyncio.fixture
async def wired(bot, monkeypatch):
    """Route cron's ``bot_relay.deliver`` into the fixture authority through its RPC dispatch."""
    from cron import jobs, scheduler_delivery
    from gateway import config
    from hermes_cli.gateway_client import rpc_error
    from bots import live_delivery as mailbox

    loop = asyncio.get_running_loop()
    # Cron dials the local control socket, whose interactive grant is ``session:operator``.
    connection = _rpc_connection(bot, operator=True)
    monkeypatch.setattr(connection, '_sibling_for', lambda profile: None)

    def authority_delivery(home, params):
        request = {'id': 1, 'method': 'bot_relay.deliver', 'params': params}
        reply = asyncio.run_coroutine_threadsafe(connection.dispatch(request), loop).result()
        if 'error' in reply:
            raise rpc_error(reply['error'])
        return reply['result']

    monkeypatch.setattr(mailbox, 'authority_delivery', authority_delivery)
    monkeypatch.setattr(mailbox, 'find_canonical_live_owner', lambda home: dict(
        profile_home=str(bot.home.resolve()), session_id='', lease_id='fixture', live_session_id=''))
    monkeypatch.delenv('_HERMES_CRON_EXTERNAL_WORKER', raising=False)
    monkeypatch.setattr(scheduler_delivery._sched, 'load_config', dict)
    monkeypatch.setattr(config, 'load_gateway_config', lambda: None)
    monkeypatch.setattr(jobs, 'update_job', lambda key, values: None)
    return bot


def _admissions(bot):
    return bot.authority.persistence.admissions.list(session_id=bot.chat, pending_only=False)


def _pending(bot):
    return [json.loads(path.read_text(encoding='utf-8-sig')) for path in (bot.home / 'cron' / 'bot_chat_pending').glob('*.json')]


@pytest.mark.parametrize('reason', ['runtime_draining', 'session_busy', 'queue_full'])
@pytest.mark.asyncio
async def test_a_report_refused_for_owner_state_is_parked_then_admitted_once(wired, monkeypatch, reason):
    from cron.bot_chat_legacy import drain_legacy_pending
    from cron.scheduler_delivery import _deliver_result

    bot = wired
    job = dict(id='tea', name='Tea', execution_id='run-1', deliver='bot-chat')
    refusing = _refuse(monkeypatch, reason)
    assert await asyncio.to_thread(_deliver_result, job, 'Reminder: the tea is ready') is None
    receipt = job['last_delivery_queued']['bot-chat:(own)']
    assert receipt['status'] == 'queued', job
    [record] = _pending(bot)
    assert (record['id'], record['status']) == (receipt['delivery_id'], 'queued'), record
    assert _admissions(bot) == []

    await asyncio.to_thread(drain_legacy_pending)  # still refusing: stays parked, nothing admitted
    assert [r['status'] for r in _pending(bot)] == ['queued']
    refusing.clear()
    await asyncio.to_thread(drain_legacy_pending)
    await asyncio.to_thread(drain_legacy_pending)
    [record] = _pending(bot)
    assert record['status'] == 'transferred' and record['receipt_status'] != 'failed', record
    rows = _admissions(bot)
    assert [row.request_id for row in rows] == ['bot:' + receipt['delivery_id']]
    assert 'Reminder: the tea is ready' in json.dumps(dict(rows[0].payload))


@pytest.mark.parametrize('outcome', [
    'ready', 'suspended', 'store_unavailable', 'ambiguous', 'permission_denied', 'admission_conflict',
])
@pytest.mark.asyncio
async def test_a_parked_report_sent_through_the_delivery_queue_settles_only_after_its_hand_off(wired, monkeypatch, outcome):
    """The gateway's delivery queue finishes the row once the send returns, but a parked page
    reached nobody: the run must not read as delivered until the parked hand-off happens."""
    from cron import delivery_queue
    from cron.bot_chat_legacy import drain_legacy_pending
    from cron.delivery_outcome import settled_outcome
    from cron.scheduler_delivery import _deliver_result

    job = dict(id='tea', name='Tea', execution_id='run-q', deliver='bot-chat')
    refusing = _refuse(monkeypatch, 'session_busy')
    delivery_queue.enqueue('run-q', job, 'Reminder: the tea is ready')
    send = lambda job, content, for_failure: _deliver_result(job, content, for_failure=for_failure)
    assert await asyncio.to_thread(delivery_queue.drain, send, execution_id='run-q') == 1
    queued = delivery_queue.get_status('run-q')
    assert queued is not None and queued['status'] == 'delivered'
    assert settled_outcome('run-q') is None  # parked: still in flight, not delivered
    refusing.clear()
    if outcome == 'suspended':
        from cron import bot_chat_legacy
        store = wired.authority.runner.session_store
        route = wired.authority.sessions[wired.chat].route
        assert store.suspend_session(route)
        for _ in range(3):
            await asyncio.to_thread(drain_legacy_pending)
            [record] = _pending(wired)
            assert record['status'] == 'queued' and not record.get('refusals')
            monkeypatch.setattr(bot_chat_legacy, '_now', lambda: record.get('retry_at', 0) + 1)
        store._update_entry(route, lambda entry: setattr(entry, 'suspended', False))
    elif outcome in ('store_unavailable', 'ambiguous'):
        # Point only the parked target at an offline path (the fixture's
        # open SQLite file cannot be renamed on Windows).
        [path] = (wired.home / 'cron' / 'bot_chat_pending').glob('*.json')
        [record] = _pending(wired)
        if outcome == 'ambiguous':
            path.write_text(json.dumps(dict(record, status='ambiguous')), encoding='utf-8')
            await asyncio.to_thread(drain_legacy_pending)
            assert settled_outcome('run-q') == 'failed' and not _admissions(wired)
            return
        path.write_text(json.dumps(dict(record, home=str(wired.home / 'offline'))), encoding='utf-8')
        await asyncio.to_thread(drain_legacy_pending)
        [pending] = _pending(wired)
        assert pending['status'] == 'queued' and not pending.get('refusals')
        assert settled_outcome('run-q') is None and not _admissions(wired)
        pending['home'] = record['home']
        path.write_text(json.dumps(pending), encoding='utf-8')
    elif outcome != 'ready':
        refusal = _refuse(monkeypatch, outcome)
        await asyncio.to_thread(drain_legacy_pending)
        refusal.clear()
    await asyncio.to_thread(drain_legacy_pending)
    if outcome in ('permission_denied', 'admission_conflict'):
        [record] = _pending(wired)
        assert record['status'] == 'failed' and record['error']
        assert settled_outcome('run-q') == 'failed' and not _admissions(wired)
        return
    assert len(_admissions(wired)) == 1
    assert [r['status'] for r in _pending(wired)] == ['transferred']
    assert settled_outcome('run-q') == 'delivered'


@pytest.mark.asyncio
async def test_a_final_refusal_is_still_a_failed_delivery(wired, monkeypatch):
    """A refusal about the delivery itself is final: booked failed, nothing parked or resent."""
    from cron.scheduler_delivery import _deliver_result

    bot = wired
    job = dict(id='tea', name='Tea', execution_id='run-1', deliver='bot-chat')
    _refuse(monkeypatch, 'permission_denied')
    error = await asyncio.to_thread(_deliver_result, job, 'Reminder: the tea is ready')
    assert error and 'permission_denied' in error, error
    assert _pending(bot) == []
    assert _admissions(bot) == []

@pytest.mark.parametrize('permanent', [
    ['invalid_params', 'session_missing', 'permission_denied'],
    ['profile_mismatch'] * 3,
    ['session_reset'] * 3,
])
@pytest.mark.asyncio
async def test_only_definite_refusals_spend_the_parked_delivery_budget(wired, monkeypatch, permanent):
    from bots import live_delivery
    from cron import bot_chat_legacy, delivery_queue, incidents, jobs
    from cron.delivery_outcome import settled_outcome
    from cron.scheduler_delivery import _deliver_result
    from gateway import session_bot
    from persistence.core.errors import AuthorityRefusal

    job = dict(id='tea', name='Tea', execution_id='parked', deliver='bot-chat')
    busy = _refuse(monkeypatch, 'session_busy')
    delivery_queue.enqueue('parked', job, 'Tea is ready')
    await asyncio.to_thread(delivery_queue.drain, _deliver_result, execution_id='parked')
    busy.clear()

    monkeypatch.setattr(jobs, 'get_job', lambda key: dict(job, failure_deliver='telegram:123'))
    target = session_bot._target
    if 'session_reset' in permanent:
        store = wired.authority.persistence
        pin = wired.chat
        store.bindings.reset_target(epoch=wired.authority.epoch, parent_session_id=pin,
                                    entry=dict(store.bindings.receipt(pin).entry, session_id='next'))
        owner = live_delivery.find_canonical_live_owner(wired.home)
        monkeypatch.setattr(live_delivery, 'find_canonical_live_owner', lambda home: dict(owner, session_id=pin))
    calls = []

    async def refuse(*args, **kwargs):
        calls.append(reason)
        if reason == 'session_reset':
            return await target(*args, **kwargs)
        if reason == 'session_missing':
            raise AuthorityRefusal('not_found', field='session_id', detail=reason)
        raise AuthorityRefusal(reason)

    monkeypatch.setattr(session_bot, '_target', refuse)
    transient = ['admission_conflict', 'session_busy', 'not_found'] * 3
    for refusal in permanent:
        for reason in [*transient, refusal]:
            # Each drain reads the file afresh. Advance past any scheduled backoff.
            [record] = _pending(wired)
            assert record['status'] == 'queued'
            if 'retry_at' in record:
                deadline = record['retry_at']
                monkeypatch.setattr(bot_chat_legacy, '_now', lambda: deadline + 1)
            await asyncio.to_thread(bot_chat_legacy.drain_legacy_pending)
    [record] = _pending(wired)
    assert calls == [reason for refusal in permanent for reason in [*transient, refusal]]
    assert record['status'] == 'failed', record
    assert settled_outcome('parked') == 'failed'
    assert any(row['job_id'] == job['id'] for row in incidents.list_incidents())
    assert delivery_queue.get_status('parked:delivery-failure')['status'] == 'pending'
    before = calls.copy()
    await asyncio.to_thread(bot_chat_legacy.drain_legacy_pending)
    assert calls == before and _admissions(wired) == []
