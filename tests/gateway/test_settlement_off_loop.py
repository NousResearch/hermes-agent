"""Settlement's write runs off the owner loop; completion, idle info and waiters keep their order."""
import asyncio
import threading

import pytest

from gateway.session_contract import Submission
from tests.gateway.fixtures.storage_handles import close_storage_handles
from tests.gateway.test_session_authority_cancel_settlement import _authority, ACTOR, REF
from tests.waiting import async_wait_until


@pytest.mark.asyncio
async def test_settlement_write_leaves_the_loop_free_and_publishes_in_order(tmp_path, monkeypatch):
    from tests.fixtures.storage_holder import admission_store_operation
    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    loop_ran, writing, events, served_during_write = threading.Event(), threading.Event(), [], []
    authority.sessions['s'].event_stream.observers.add(
        lambda frame: events.append((frame['params']['type'], frame['params']['payload'].get('running'))))

    async def execute(owner, ref, row):
        owner.pending_results[row['admission_id']] = {'result': {'final_response': 'done'}, 'usage': {}}
        return 'done'
    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    settle = admission_store_operation('settle_session_input')

    def slow_settle(*args, **kwargs):
        # A contended writer: the owner loop must keep serving other work meanwhile.
        writing.set()
        served_during_write.append(loop_ran.wait(2))
        return settle(*args, **kwargs)
    monkeypatch.setattr('persistence.sqlite.authority._admission_store.settle_session_input', slow_settle)

    async def other_session_work():
        # Runs on the owner loop only once the settlement write is in flight off it.
        await async_wait_until(writing.is_set, timeout=10, what='the settlement write to start')
        loop_ran.set()

    with db:
        receipt = await authority.submit(ACTOR, Submission('work', REF, {'text': 'work'}, 'queue'))
        waiter = authority.waiters.setdefault(receipt.admission_id, asyncio.get_running_loop().create_future())

        def resolved(_):
            events.append(('waiter', authority.persistence.admissions.get(admission_id=receipt.admission_id).status))
        waiter.add_done_callback(resolved)
        events.clear()
        other = asyncio.create_task(other_session_work())
        await asyncio.wait_for(authority._drain(REF), 5)
        await other
        await asyncio.sleep(0)
    assert served_during_write == [True], 'the settlement write blocked the owner loop'
    assert events[-3:] == [('message.complete', None), ('session.info', False), ('waiter', 'terminal')], events


@pytest.mark.asyncio
async def test_a_result_with_lone_surrogates_settles_and_the_fifo_moves_on(tmp_path, monkeypatch):
    """#144413: tool output decoded with ``surrogateescape`` (or a provider's split emoji) rides the
    captured result into the settlement write; SQLite refused it, the turn went ``unknown`` and
    paused every message queued behind it."""
    from persistence.sqlite.conversation._store.terminal import RESULT_PREFIX, load_result
    from tests.fixtures.storage_holder import raw_holder
    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)

    async def execute(owner, ref, row):
        owner.pending_results[row['admission_id']] = {'result': {
            'final_response': 'done', 'tool_output': 'Umlaut \udcc3 and \ud83c\udfae'}, 'usage': {}}
        return 'done'
    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)

    with db:
        first = await authority.submit(ACTOR, Submission('work', REF, {'text': 'work'}, 'queue'))
        follower = await authority.submit(ACTOR, Submission('next', REF, {'text': 'next'}, 'queue'))
        await asyncio.wait_for(authority._drain(REF), 5)
        admissions = authority.persistence.admissions
        settled = admissions.get(admission_id=first.admission_id)
        assert (settled.status, settled.outcome) == ('terminal', 'completed')
        assert admissions.get(admission_id=follower.admission_id).status == 'terminal'
        raw = raw_holder(authority.persistence)._conn.execute(
            'SELECT value FROM state_meta WHERE key=?', (RESULT_PREFIX + first.admission_id,)).fetchone()[0]
        assert load_result(raw)['result']['tool_output'] == 'Umlaut \ufffd and \U0001f3ae'
