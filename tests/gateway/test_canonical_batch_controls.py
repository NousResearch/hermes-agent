"""Inert owner, socket lane and recipient accounting checks for a parked batch."""
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from gateway import session_local_adoption, session_server_requests as requests
from gateway.session_controls import AuthorityConnection
from tests.gateway.fixtures.canonical_batch_owner import Peer, QUESTIONS, make_owner, opening, rpc
from tests.waiting import async_wait_until
from tui_gateway.server_requests import NOT_SHOWN_CODE
from tui_gateway.ws import _WSDispatchLanes


class _SocketPeer(Peer):
    async def write_async(self, frame):
        return self.write(frame)


async def _viewer(owner, *, projected):
    peer = _SocketPeer()
    connection = AuthorityConnection(owner, peer, {'user_id': 'owner'}, operator=True)
    if projected:
        await rpc(connection, 'client.capabilities')
        await rpc(connection, 'client.capabilities', canonical_clarify_projection_v1=True)
    assert 'result' in await rpc(connection, 'session.resume', session_id='s')
    return connection


@pytest.mark.asyncio
@pytest.mark.parametrize('other_answers', [True, False])
async def test_projected_decline_only_counts_for_its_viewer(tmp_path, monkeypatch, other_answers):
    owner = await make_owner(tmp_path, monkeypatch, None)
    projected = await _viewer(owner, projected=True)
    legacy = await _viewer(owner, projected=False)
    stream = owner.sessions['s'].event_stream
    owner.executing['s'] = 1
    waiter = asyncio.create_task(asyncio.to_thread(
        requests.ask_viewer_result, stream, 's', 'clarify', {'questions': QUESTIONS},
        qids=['q0', 'q1'], batch_owner=(owner, 1), timeout=5))
    try:
        batch = await opening(projected.transport)
        params = {'session_id': 's', 'request_id': batch['request_id'], 'identity': batch['identity']}
        frame = {'id': 'decline', 'method': 'clarify.batch.respond', 'params': {
            **params, 'result': {'answers': {}, 'outcome': 'declined'}}}
        owner.runner._draining = True
        # With no serial worker running, the socket reader must dispatch the live answer inline.
        lanes = _WSDispatchLanes('fixture')
        lanes.transport = projected.transport
        lanes.authority_connection = projected
        await lanes.queue_request({'id': 'lock', 'method': 'clarify.batch.lock', 'params': {
            **params, 'question_id': 'q1', 'answer': None}})
        assert projected.transport.frames[-1]['result'] == {'status': 'ok', 'remaining': ['q0']}
        malformed = await rpc(projected, 'clarify.batch.respond', **params, result={
            'answers': {'q0': 'blue'}, 'outcome': 'declined'})
        assert malformed['error']['message'] == 'invalid_params'
        await lanes.queue_request(frame)
        reply = projected.transport.frames[-1]
        assert reply['result'] == {'status': 'ok'}
        assert requests.waiting(stream, 's', 'clarify')
        if other_answers:
            await legacy.dispatch({'id': batch['request_id'], 'result': {
                'answers': {'q0': 'blue'}, 'outcome': 'submitted'}})
            expected = {'answers': {'q0': 'blue', 'q1': None}, 'outcome': 'submitted'}
        else:
            await legacy.dispatch({'id': batch['request_id'], 'error': {'code': NOT_SHOWN_CODE}})
            expected = {'answers': {'q1': None}, 'outcome': 'cancelled'}
        assert not requests.waiting(stream, 's', 'clarify')
        assert await waiter == expected
    finally:
        requests.withdraw(stream, 's', 'clarify')
        await waiter
        await projected.close()
        await legacy.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('folded', [False, True])
@pytest.mark.parametrize('drain_at_lookup', [False, True])
async def test_draining_replay_is_live_only(tmp_path, monkeypatch, folded, drain_at_lookup):
    owner = await make_owner(tmp_path, monkeypatch, None)
    connection = await _viewer(owner, projected=True)
    lookups, authorizations = [], []
    authorize = owner.authorize

    def due(authority, sid):
        lookups.append(sid)
        authority.runner._draining = True

    def watch_authorize(actor, ref, capability, *, live_only=False):
        authorizations.append(ref.session_id)
        return authorize(actor, ref, capability, live_only=live_only)

    monkeypatch.setattr(session_local_adoption, '_due', due)
    monkeypatch.setattr(owner, 'authorize', watch_authorize)
    try:
        owner.runner._draining = not drain_at_lookup
        if folded:
            result = (await rpc(connection, 'client.hello', watermarks={'cold': 0, 's': 0}))['result']
            windows = {entry['session_id']: entry for entry in result['per_session_replay']}
            reason = windows['cold']['error']
            assert windows['s']['error'] is None
        else:
            cold = await rpc(connection, 'session.events.since', session_id='cold', last_seen=0)
            reason = cold['error']['message']
            assert 'result' in await rpc(connection, 'session.events.since', session_id='s', last_seen=0)
        assert reason == 'runtime_draining'
        assert lookups == (['cold'] if drain_at_lookup else [])
        assert 'cold' not in authorizations
    finally:
        await connection.close()


@pytest.mark.asyncio
async def test_projected_batch_only_opens_for_answerers(tmp_path, monkeypatch):
    owner = await make_owner(tmp_path, monkeypatch, None)
    answerer = await _viewer(owner, projected=True)
    raw_reader, canonical_reader = [AuthorityConnection(owner, Peer(), {
        'user_id': 'owner', 'capabilities': ['session:read']}) for _ in range(2)]
    # Eligibility takes precedence over the transport's encoding preference.
    canonical_reader.transport.canonical_clarify_projection = True
    for reader in (raw_reader, canonical_reader):
        assert 'result' in await rpc(reader, 'session.resume', session_id='s')
    stream = owner.sessions['s'].event_stream
    owner.executing['s'] = 1
    waiter = asyncio.create_task(asyncio.to_thread(
        requests.ask_viewer_result, stream, 's', 'clarify', {'questions': QUESTIONS},
        qids=['q0', 'q1'], batch_owner=(owner, 1), timeout=5))
    try:
        batch = await opening(answerer.transport)
        rid = batch['request_id']
        reply = await rpc(answerer, 'clarify.batch.respond', session_id='s', request_id=rid,
                          identity=batch['identity'], result={'answers': {}, 'outcome': 'declined'})
        assert not any(frame.get('id') == rid for frame in raw_reader.transport.frames)
        assert not any(frame.get('params', {}).get('type') == 'clarify.batch.request'
                       for frame in canonical_reader.transport.frames)
        assert reply['result'] == {'status': 'ok'}
        assert not requests.waiting(stream, 's', 'clarify')
        assert await waiter == {'answers': {}, 'outcome': 'cancelled'}
    finally:
        requests.withdraw(stream, 's', 'clarify')
        await waiter
        for connection in (answerer, raw_reader, canonical_reader):
            await connection.close()


@pytest.mark.asyncio
async def test_viewer_detach_during_batch_publication_keeps_other_answerer(tmp_path, monkeypatch):
    owner = await make_owner(tmp_path, monkeypatch, None)
    answerer = await _viewer(owner, projected=True)
    leaving = await _viewer(owner, projected=False)
    stream = owner.sessions['s'].event_stream
    owner.executing['s'] = 1
    loop = asyncio.get_running_loop()
    selecting, detached = asyncio.Event(), threading.Event()
    may_settle = requests.may_settle

    def pause_selection(authority, actor, sid, events):
        if actor == answerer.actor and not detached.is_set():
            loop.call_soon_threadsafe(selecting.set)
            assert detached.wait(5), 'normal detach did not finish during selection'
        return may_settle(authority, actor, sid, events)

    monkeypatch.setattr(requests, 'may_settle', pause_selection)
    waiter = asyncio.create_task(asyncio.to_thread(
        requests.ask_viewer_result, stream, 's', 'clarify', {'questions': QUESTIONS},
        qids=['q0', 'q1'], batch_owner=(owner, 1), timeout=5))
    try:
        await asyncio.wait_for(selecting.wait(), timeout=5)
        reply = await rpc(leaving, 'session.detach', session_id='s', subscription_id=leaving.subscriptions['s'])
        assert reply['result']['detached'] is True
        detached.set()
        await async_wait_until(lambda: waiter.done() or any(
            f.get('params', {}).get('type') == 'clarify.batch.request' for f in answerer.transport.frames))
        if waiter.done():
            await waiter  # surface a producer exception, not a missing-frame timeout
        batch = await opening(answerer.transport)
        result = {'answers': {'q0': 'blue'}, 'outcome': 'submitted'}
        reply = await rpc(answerer, 'clarify.batch.respond', session_id='s', request_id=batch['request_id'],
                          identity=batch['identity'], result=result)
        assert reply['result'] == {'status': 'ok'}
        assert await waiter == result
        assert not any(frame.get('method') == 'clarify' for frame in leaving.transport.frames)
    finally:
        detached.set()
        requests.withdraw(stream, 's', 'clarify')
        try:
            await asyncio.gather(waiter, return_exceptions=True)
        finally:
            await answerer.close()
            await leaving.close()


@pytest.mark.asyncio
async def test_cold_adoption_deferred_when_lookup_overlaps_drain(tmp_path, monkeypatch):
    owner = await make_owner(tmp_path, monkeypatch, None)
    writes = []

    def due(authority, sid):
        authority.runner._draining = True
        return {'session_id': sid}

    monkeypatch.setattr(session_local_adoption, '_due', due)
    monkeypatch.setattr(session_local_adoption, '_adopt', lambda *args: writes.append(args))
    assert not await session_local_adoption.adopt_before_restore(owner, 'cold')
    assert writes == []


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['direct', 'folded', 'scheduled'])
async def test_queued_cold_adoption_never_starts_after_drain(tmp_path, monkeypatch, path):
    from gateway import session_local_recovery

    owner = await make_owner(tmp_path, monkeypatch, None)
    connection = await _viewer(owner, projected=True)
    loop = asyncio.get_running_loop()
    submit = loop.run_in_executor
    queued, release = asyncio.Event(), threading.Event()
    receipt = {'session_id': 'cold'}
    writes, restores = [], []

    with ThreadPoolExecutor(max_workers=1) as pool:
        blocker = None

        def hold_worker():
            assert release.wait(5), 'test did not release the queued adoption'

        def due(authority, sid):
            nonlocal blocker
            blocker = pool.submit(hold_worker)
            return receipt

        def use_test_executor(executor, func, *args):
            result = submit(pool if executor is None else executor, func, *args)
            if executor is None and blocker is not None:
                queued.set()
            return result

        with monkeypatch.context() as patch:
            patch.setattr(loop, 'run_in_executor', use_test_executor)
            patch.setattr(session_local_adoption, '_due', due)
            patch.setattr(session_local_adoption, '_adopt', lambda *args: writes.append(args))
            patch.setattr(session_local_recovery, 'restore_local_session', lambda *args: restores.append(args))
            if path == 'scheduled':
                blocker = pool.submit(hold_worker)
                session_local_adoption.schedule_adoption(owner, 'cold', receipt)
                request = owner._local_adoptions['cold']
            elif path == 'folded':
                request = asyncio.create_task(rpc(connection, 'client.hello', watermarks={'cold': 0, 's': 0}))
            else:
                request = asyncio.create_task(rpc(connection, 'session.events.since', session_id='cold', last_seen=0))
            try:
                await asyncio.wait_for(queued.wait(), timeout=5)
                assert blocker is not None and not blocker.done()
                owner.runner._draining = True
            finally:
                release.set()
                reply = await request
                await connection.close()

    assert writes == []
    assert restores == []
    assert 'cold' not in owner.sessions
    if path == 'direct':
        assert reply['error']['message'] == 'runtime_draining'
    elif path == 'folded':
        windows = {entry['session_id']: entry for entry in reply['result']['per_session_replay']}
        assert windows['cold']['error'] == 'runtime_draining'
        assert windows['s']['error'] is None


@pytest.mark.asyncio
async def test_batch_controls_never_adopt_a_cold_session(tmp_path, monkeypatch):
    owner = await make_owner(tmp_path, monkeypatch, None)
    connection = await _viewer(owner, projected=True)
    adopted = []

    async def adopt(authority, sid):
        adopted.append((authority, sid))

    monkeypatch.setattr(session_local_adoption, 'adopt_before_restore', adopt)
    identity = {'profile_id': owner.profile_id, 'authority_epoch': owner.epoch,
                'execution_generation': 1, 'stream_id': 'fixture'}
    try:
        for draining in (False, True):
            owner.runner._draining = draining
            for method, fields in (
                ('clarify.batch.lock', {'question_id': 'q0', 'answer': None}),
                ('clarify.batch.respond', {'result': {'outcome': 'cancelled', 'answers': {}}}),
            ):
                reply = await rpc(connection, method, session_id='cold', request_id='srq-fixture',
                                  identity=identity, **fields)
                assert reply['error']['message'] == 'permission_denied'
        assert adopted == []
        assert 'cold' not in owner.sessions
    finally:
        await connection.close()


@pytest.mark.asyncio
async def test_batch_representation_is_fixed_per_transport_and_reconnect_can_answer(tmp_path, monkeypatch):
    owner = await make_owner(tmp_path, monkeypatch, None)
    original = await _viewer(owner, projected=True)
    legacy = await _viewer(owner, projected=False)
    stream = owner.sessions['s'].event_stream
    owner.executing['s'] = 1

    def negotiate_between_publications(frame):
        if frame['params']['type'] == 'clarify.batch.request':
            original.transport.canonical_clarify_projection = False
            legacy.transport.canonical_clarify_projection = True

    stream.observers.add(negotiate_between_publications)
    waiter = asyncio.create_task(asyncio.to_thread(
        requests.ask_viewer_result, stream, 's', 'clarify', {'questions': QUESTIONS},
        qids=['q0', 'q1'], batch_owner=(owner, 1), timeout=5))
    reconnected = None
    try:
        batch = await opening(original.transport)
        rid = batch['request_id']
        await async_wait_until(lambda: any(frame.get('id') == rid for frame in legacy.transport.frames))
        assert not any(frame.get('id') == rid for frame in original.transport.frames)
        original_replay = (await rpc(original, 'session.events.since', session_id='s', last_seen=0))['result']
        assert original_replay['open_requests'] == []
        assert original_replay['clarify_batches'][0]['request_id'] == rid
        raw_replay = (await rpc(legacy, 'session.events.since', session_id='s', last_seen=0))['result']
        assert raw_replay['open_requests'][0]['id'] == rid
        assert raw_replay['clarify_batches'] == []
        params = {'session_id': 's', 'request_id': rid, 'identity': batch['identity']}
        assert (await rpc(original, 'clarify.batch.respond', **params, result={
            'answers': {}, 'outcome': 'declined'}))['result'] == {'status': 'ok'}
        await original.close()
        reconnected = await _viewer(owner, projected=True)
        recovered = (await rpc(reconnected, 'session.events.since', session_id='s', last_seen=0))['result']
        assert recovered['clarify_batches'][0]['request_id'] == rid
        await legacy.dispatch({'id': rid, 'error': {'code': NOT_SHOWN_CODE}})
        assert requests.waiting(stream, 's', 'clarify')
        result = {'answers': {'q0': 'blue'}, 'outcome': 'submitted'}
        assert (await rpc(reconnected, 'clarify.batch.respond', **params, result=result))['result'] == {'status': 'ok'}
        assert await waiter == result
    finally:
        requests.withdraw(stream, 's', 'clarify')
        await waiter
        await original.close()
        await legacy.close()
        if reconnected is not None:
            await reconnected.close()
