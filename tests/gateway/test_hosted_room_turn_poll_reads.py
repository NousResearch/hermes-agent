"""Watching a running member turn reads that turn's receipt, not the member's whole past.

The room worker looks for the running turn's receipt several times a second until it lands. A member keeps
one session per room, so its transcript and finished turns only grow: a poll that reads them makes every
turn of a long group chat slower than the last.
"""
import pytest
from persistence.gateway.hosted_rooms import HostedTaskIdentity
from tui_gateway.hosted_room_driver import HostedRoomRuntime

COORDS = {'profile': 'default', 'source': 'bot_room'}


@pytest.fixture(name='member')
def member_fixture(hosted_owner):
    from gateway.session_hosted_rpc import HostedRoomAuthorityRPC
    authority, loop, principal, _ = hosted_owner
    rpc = HostedRoomAuthorityRPC(authority, loop, room_id='room', member_id='member', profile='default',
                                 principal=principal, authorize=lambda *args: True)
    sid = rpc.create(**COORDS, title='Group: room')['session_id']
    return authority, rpc, sid


def _submit(rpc, sid, n, delivered):
    identity = HostedTaskIdentity('room', f'task-{n}', 'thread', f'turn-{n}')
    rpc.submit(**COORDS, session_id=sid, prompt=f'input {n}', task=identity, execution_generation=1,
               on_terminal=delivered.append)
    return {'identity': identity, 'execution_generation': 1}


def _settle(authority, sid, text):
    row = authority.persistence.admissions.claim(epoch=authority.epoch, session_id=sid)
    authority.persistence.admissions.settle(
        epoch=authority.epoch, admission_id=row.admission_id, generation=row.generation, outcome='completed',
        result={'result': {'final_response': text}, 'usage': {}})


def _poll(rpc, sid, task):
    """The two reads one pass of the worker's wait makes."""
    return HostedRoomRuntime._terminal_from_history(rpc, 'default', sid, task), rpc.info(**COORDS, session_id=sid)


def test_a_poll_decodes_no_past_result_and_still_finds_its_own(member, monkeypatch):
    from gateway import session_local_recovery, session_results
    authority, rpc, sid = member
    delivered = []
    for n in range(6):
        _submit(rpc, sid, n, delivered)
        _settle(authority, sid, f'reply {n}')
        rpc.info(**COORDS, session_id=sid)
    assert [receipt['text'] for receipt in delivered] == [f'reply {n}' for n in range(6)]

    reads = []
    original = session_results.admission_result
    monkeypatch.setattr(session_results, 'admission_result',
                        lambda store, admission_id, **kw: reads.append(admission_id) or original(store, admission_id, **kw))
    transcripts = []
    display = session_local_recovery.display_rows
    monkeypatch.setattr(session_local_recovery, 'display_rows',
                        lambda *args: transcripts.append(args) or display(*args))
    running = _submit(rpc, sid, 6, delivered)
    receipt, info = _poll(rpc, sid, running)
    assert receipt is None and info['active'] and info['task_id'] == 'task-6'
    assert (reads, transcripts) == ([], []), 'nothing finished, so nothing past is read'

    _settle(authority, sid, 'reply 6')
    receipt, info = _poll(rpc, sid, running)
    assert receipt.status == 'settled' and receipt.result['text'] == 'reply 6' and not info['active']
    assert len(set(reads)) == 1 and not transcripts
    assert [row['text'] for row in delivered[6:]] == ['reply 6'], 'its callback fires once'


def test_a_receipt_of_another_attempt_is_never_taken(member):
    authority, rpc, sid = member
    task = _submit(rpc, sid, 0, [])
    _settle(authority, sid, 'first attempt')
    retried = {**task, 'execution_generation': 2}
    assert HostedRoomRuntime._terminal_from_history(rpc, 'default', sid, retried) is None
    assert HostedRoomRuntime._terminal_from_history(rpc, 'default', sid, task).result['text'] == 'first attempt'


def test_a_turn_that_settles_between_the_two_status_reads_is_not_reported_idle(member, monkeypatch):
    authority, rpc, sid = member
    delivered = []
    _submit(rpc, sid, 0, delivered)
    settled = []

    def settle_after(read):
        def wrapped(*args, **kwargs):
            rows = read(*args, **kwargs)
            if not settled:
                settled.append(_settle(authority, sid, 'the answer'))
            return rows
        return wrapped

    monkeypatch.setattr(rpc, '_rows', settle_after(rpc._rows))
    monkeypatch.setattr(rpc, '_finished', settle_after(rpc._finished))
    assert rpc.info(**COORDS, session_id=sid)['active'] or delivered
    assert not rpc.info(**COORDS, session_id=sid)['active']
    assert [receipt['text'] for receipt in delivered] == ['the answer']


def test_a_member_on_another_gateway_is_read_through_its_history(member):
    """An older gateway ignores ``attempt`` and answers its newest receipts only."""
    authority, rpc, sid = member
    task = _submit(rpc, sid, 0, [])
    _settle(authority, sid, 'an old answer')

    class Elsewhere:
        served_elsewhere = True
        history = staticmethod(rpc.history)

        def results(self, **kwargs):
            return []

    assert HostedRoomRuntime._terminal_from_history(Elsewhere(), 'default', sid, task).result['text'] == 'an old answer'
