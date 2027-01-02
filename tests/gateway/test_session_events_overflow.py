"""A subscriber that overflows its bounded mailbox must learn it, not stay silently stale."""
import asyncio
import queue
import threading
from types import SimpleNamespace

import pytest
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


class Peer:
    def __init__(self, gate=None):
        self.frames = queue.Queue()
        self.gate = gate
        self.entered = threading.Event()

    def write(self, frame):
        self.entered.set()
        if self.gate is not None:
            self.gate.wait()
        self.frames.put(frame)
        return True

    def close(self):
        return None


@pytest.mark.asyncio
async def test_overflowed_subscriber_is_detached_and_told_to_resume(tmp_path):
    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_contract import SessionRef
    from gateway.session_controls import AuthorityConnection
    from tui_gateway.transport import FanoutTransport

    with storage_handle(tmp_path) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='owner')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id='owned', instance_id='owner', epoch=epoch, persistence=storage_handle(tmp_path))
        live = authority.sessions['s'] = LiveSession(None, 'route')
        ref = SessionRef('owned', 's')
        gate = threading.Event()
        healthy, slow = Peer(), Peer(gate)
        fast, stalled = [AuthorityConnection(authority, peer, {'user_id': 'viewer-' + str(i)}) for i, peer in enumerate((healthy, slow))]
        try:
            await fast.resume(ref, {})
            await stalled.resume(ref, {})
            assert len(live.subscribers) == 2
            total = FanoutTransport._MAX_PENDING_FRAMES + 2
            delivered = []
            for n in range(total):
                live.event_stream.publish('s', {'n': n}, event_type='message.delta')
                if n == 0:
                    # The drain thread takes everything queued as ONE batch: wait until it holds
                    # frame 0 alone, blocked in write, so frames 1.. fill the mailbox to the cap
                    # instead of riding along in a late-starting thread's first batch.
                    assert await asyncio.to_thread(slow.entered.wait, 5), 'stalled writer never started'
                # Pace the healthy reader by receipt so only the stalled peer's backlog grows.
                delivered.append(await asyncio.to_thread(healthy.frames.get, True, 5))
            # The healthy viewer saw the whole turn; the stalled one lost its subscription
            # while its socket stayed open, and its next frame says so.
            assert [frame['params']['payload']['n'] for frame in delivered] == list(range(total))
            assert list(live.subscribers.values()) == [fast.actor], 'overflowed subscriber kept its stale subscription'
            assert (await stalled.dispatch({'id': 1, 'method': 'ping', 'params': {}})).get('result') is not None
            gate.set()
            seen = []
            while True:
                frame = await asyncio.to_thread(slow.frames.get, True, 5)
                seen.append(frame['params']['type'])
                if frame['params']['type'] == 'session.replay_gap':
                    break
            assert frame['params']['session_id'] == 's'
            assert frame['params']['payload']['latest_seq'] <= live.event_stream.watermark()[1]
            assert frame['params']['payload']['replay_epoch'] == live.event_stream.watermark()[0]
            assert seen.count('session.replay_gap') == 1
            # Nothing else reaches the retired subscription until it resumes for a snapshot.
            live.event_stream.publish('s', {'n': 'after'}, event_type='message.delta')
            assert (await asyncio.to_thread(healthy.frames.get, True, 5))['params']['payload'] == {'n': 'after'}
            with pytest.raises(queue.Empty):
                slow.frames.get(timeout=0.5)
            await stalled.resume(ref, {})
            assert len(live.subscribers) == 2
            live.event_stream.publish('s', {'n': 'resumed'}, event_type='message.delta')
            assert (await asyncio.to_thread(slow.frames.get, True, 5))['params']['payload'] == {'n': 'resumed'}
        finally:
            gate.set()
            await fast.close()
            await stalled.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('overflow', ['none', 'entries', 'bytes'])
async def test_resume_reports_a_replay_gap_after_a_clean_read(tmp_path, overflow):
    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_contract import SessionRef
    from gateway.session_controls import AuthorityConnection
    from tui_gateway import event_replay

    with storage_handle(tmp_path) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='owner')
        authority = SessionAuthority(
            SimpleNamespace(_draining=False), profile_id='owned', instance_id='owner',
            epoch=epoch, persistence=storage_handle(tmp_path))
        live = authority.sessions['s'] = LiveSession(None, 'route')
        ref = SessionRef('owned', 's')
        late = Peer()
        b = AuthorityConnection(authority, late, {'user_id': 'viewer'})
        try:
            replay_epoch, sequence = live.event_stream.watermark()
            replay = (await b.dispatch({'id': 1, 'method': 'session.events.since', 'params': {
                'session_id': 's', 'replay_epoch': replay_epoch,
                'last_sequence': sequence}}))['result']
            assert not replay['snapshot_required']
            if overflow == 'entries':
                for index in range(event_replay._REPLAY_BUFFER_MAX):
                    live.event_stream.publish('s', {'tool_id': str(index), 'result': 'x'},
                                              event_type='tool.complete')
            elif overflow == 'bytes':
                live.event_stream.publish('s', {'tool_id': 'large',
                    'result': 'x' * event_replay._REPLAY_BUFFER_BYTES_MAX}, event_type='tool.complete')
            live.event_stream.publish('s', {'text': 'done'}, event_type='message.complete')

            snapshot = await b.resume(ref, {'omit_messages': True})
            frame = late.frames.get_nowait()['params']
            if overflow == 'none':
                assert frame['type'] == 'message.complete'
                assert frame['payload']['text'] == 'done'
            else:
                assert frame['type'] == 'session.replay_gap'
                assert frame['session_id'] == 's'
                assert frame['payload']['replay_epoch'] == snapshot['replay_epoch']
                assert frame['payload']['latest_seq'] == snapshot['last_sequence']
            assert late.frames.empty()
        finally:
            await b.close()
