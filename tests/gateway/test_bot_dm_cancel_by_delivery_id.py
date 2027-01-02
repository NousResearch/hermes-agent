"""A ``message_agent`` sender's cancel by delivery id reaches the delivery's one automatic retry.

``gateway/session_bot_cancel.py`` decides on the owner, under the mailbox lock that admits the
retry (``gateway/session_bot.py::_maybe_retry``), so a cancel landing after the first attempt
failed but before its retry ran withdraws that retry for good instead of reporting "already
finished" while the retry goes on to run.
"""
import asyncio

import pytest

from persistence.core.errors import AuthorityRefusal
from tests.gateway import test_session_bot_retry as retry_suite
from tests.gateway.test_session_bot_retry import KEY, _admissions, _settle_quietly

bot = retry_suite.bot  # the retry suite's owner fixture: a real authority and Bot Chat

AUTHOR = {'id': 'bot:scribe', 'name': 'scribe', 'is_bot': True}


@pytest.mark.asyncio
async def test_cancel_after_a_transient_failure_withdraws_the_retry_for_good(bot, monkeypatch):
    from gateway.session_bot import deliver, recover_bot_deliveries
    from gateway.session_bot_cancel import cancel
    from bots.live_delivery import read_delivery_result
    admit = bot.authority.admit_automation
    blocked, full = [], [True]

    async def full_for_the_retry(adapter, event, identity):
        if identity.endswith(':retry') and full[0]:
            blocked.append(identity)  # the retry is owed but not admitted yet: the cancel's window
            raise AuthorityRefusal('queue_full')
        return await admit(adapter, event, identity)

    monkeypatch.setattr(bot.authority, 'admit_automation', full_for_the_retry)
    bot.errors[:] = ['Error code: 429 - rate limit exceeded']
    await deliver(bot.connection, dict(id=KEY, profile='default', message='ping', author=AUTHOR))
    from tests.waiting import async_wait_until
    await async_wait_until(lambda: blocked, timeout=10, what='the owner to owe the retry')
    await _settle_quietly(bot)

    stranger = await asyncio.gather(cancel(bot.connection, dict(id=KEY, profile='default', author_id='bot:other')),
                                    return_exceptions=True)
    answer = await cancel(bot.connection, dict(id=KEY, profile='default', author_id='bot:scribe'))
    # The queue has room again: a wake or an owner restart would admit the owed retry now.
    full[0] = False
    await recover_bot_deliveries(bot.authority)
    await _settle_quietly(bot)

    assert isinstance(stranger[0], AuthorityRefusal) and stranger[0].reason == 'permission_denied'
    assert answer == {'delivery_id': KEY, 'status': 'cancelled', 'receipt_status': 'cancelled'}
    assert [row['request_id'] for row in _admissions(bot)] == ['bot:' + KEY]  # the retry never ran
    assert (await asyncio.to_thread(read_delivery_result, bot.home, KEY))['status'] == 'cancelled'


@pytest.mark.asyncio
async def test_cancel_after_the_turn_returned_reports_finished_not_stopping(bot, monkeypatch):
    """A cancel whose Stop lands after the delivery's turn already returned (its answer stored, only
    settlement left) stopped nothing: it answers ``finished``, never ``stopping``."""
    from bots.live_delivery import read_delivery_result
    from gateway import session_settlement_recovery
    from gateway.session_bot import deliver
    from gateway.session_bot_cancel import cancel
    from gateway.session_controls import AuthorityConnection
    from dataclasses import replace
    # The chat owner's connection, with the control capability a Stop needs (as a live client's has).
    connection = AuthorityConnection(bot.authority, object(), {'user_id': 'owner'})
    owner = bot.connection.actor
    connection.actor = replace(owner, capabilities=owner.capabilities | {'session:control'})
    real_settle = session_settlement_recovery.settle_with_retry
    returned, proceed = asyncio.Event(), asyncio.Event()

    async def answered(authority, ref, row):  # as a real turn: its result is stored once it returned
        authority.pending_results[row['admission_id']] = {
            'result': {'final_response': 'pong', 'messages': []}, 'usage': {}}
        return 'pong'

    async def parked_settle(*args, **kwargs):
        if not returned.is_set():
            returned.set()
            await asyncio.wait_for(proceed.wait(), 10)
        return await real_settle(*args, **kwargs)

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', answered)
    monkeypatch.setattr(session_settlement_recovery, 'settle_with_retry', parked_settle)
    delivering = asyncio.create_task(deliver(connection, dict(id=KEY, profile='default', message='ping', author=AUTHOR)))
    try:
        await asyncio.wait_for(returned.wait(), 10)
        answer = await cancel(connection, dict(id=KEY, profile='default', author_id='bot:scribe'))
        assert answer['status'] == 'finished'
    finally:
        proceed.set()
        await asyncio.wait_for(delivering, 10)
    await _settle_quietly(bot)
    assert (await asyncio.to_thread(read_delivery_result, bot.home, KEY))['status'] != 'cancelled'
