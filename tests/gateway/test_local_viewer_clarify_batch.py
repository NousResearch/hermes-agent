"""A classic-CLI viewer's clarify batch goes out as ONE ``clarify`` request (main's batch panel shows
every question at once); the messaging path still asks one card per question."""
import threading
import time
from types import SimpleNamespace

from gateway.config import Platform


class _Peer:
    def __init__(self):
        self.frames = []

    def write(self, frame):
        self.frames.append(frame)
        return True

    def close(self):
        pass


def _turn():
    from gateway.session_events import SessionEvents
    events, peer = SessionEvents(), _Peer()
    events.fanout.attach(peer)
    authority = SimpleNamespace(sessions={'s1': SimpleNamespace(event_stream=events)})
    turn = SimpleNamespace(_approval_owner=(authority, 's1', 1), _ctx=SimpleNamespace(
        source=SimpleNamespace(platform=Platform.LOCAL), agent_holder=[SimpleNamespace(_interrupt_requested=False)]))
    return turn, peer


def _wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.01)


QUESTIONS = [{'qid': 'q0', 'question': 'colour?', 'choices': ['red', 'blue'], 'multi_select': False},
             {'qid': 'q1', 'question': 'size?', 'choices': None, 'multi_select': False}]


def test_batch_is_one_request_and_the_panels_answers_return(monkeypatch):
    from gateway.session_clarify_batch import ask_clarify_batch
    from gateway.session_server_requests import resolve
    turn, peer = _turn()
    out = {}
    worker = threading.Thread(target=lambda: out.update(ask_clarify_batch(turn, QUESTIONS)))
    worker.start()
    _wait_for(lambda: any(f.get('method') == 'clarify' for f in peer.frames))
    requests = [f for f in peer.frames if f.get('method') == 'clarify']
    assert len(requests) == 1
    params = requests[0]['params']
    assert params == {'session_id': 's1', 'questions': [
        {'qid': 'q0', 'question': 'colour?', 'choices': ['red', 'blue'], 'multi_select': False},
        {'qid': 'q1', 'question': 'size?', 'multi_select': False}]}
    from tui_gateway.contracts.registry import SERVER_REQUESTS, validate_params
    assert validate_params(SERVER_REQUESTS['clarify'], params)[1] is None
    resolve({'jsonrpc': '2.0', 'id': requests[0]['id'],
             'result': {'answers': {'q0': 'red', 'q1': None, 'zz': 'x'}, 'outcome': 'submitted'}})
    worker.join(5)
    assert out == {'answers': {'q0': 'red', 'q1': None}, 'outcome': 'submitted'}


def test_runner_routes_a_classic_cli_turn_to_the_batch(monkeypatch):
    from gateway import run_turn_progress, run_turn_runner, session_cli_turn
    import gateway.session_clarify_batch as batch
    monkeypatch.setattr(run_turn_progress, 'local_viewer_turn', lambda turn: True)
    monkeypatch.setattr(run_turn_runner, '_finite_viewer_turn', lambda: False)
    monkeypatch.setattr(batch, 'ask_clarify_batch', lambda turn, qs: {'answers': {'q0': 'blue'}, 'outcome': 'submitted'})
    runner = run_turn_runner.TurnRunner.__new__(run_turn_runner.TurnRunner)
    runner._ctx = SimpleNamespace(inbound_message_id='adm-1', source=SimpleNamespace(platform=Platform.LOCAL))
    runner._ask_clarify_question = lambda *a, **k: (_ for _ in ()).throw(AssertionError('per-card path used'))
    with session_cli_turn.cli_turn_scope('adm-1', {'clarify_batch': True}):
        assert runner._clarify_callback_sync(QUESTIONS) == {'answers': {'q0': 'blue'}, 'outcome': 'submitted'}


def test_a_cli_source_turn_the_classic_cli_did_not_submit_keeps_one_card_per_question(monkeypatch):
    """A ``cli``-source session is also driven by editors (ACP) and raw WebSocket viewers that answer
    ``clarify.request`` cards, never the batch ``clarify`` server request: only a turn the classic
    CLI submitted with ``clarify_batch`` goes to main's batch panel."""
    from gateway import run_turn_progress, run_turn_runner
    from gateway import session_cli_turn
    import gateway.session_clarify_batch as batch
    monkeypatch.setattr(run_turn_progress, 'local_viewer_turn', lambda turn: True)
    monkeypatch.setattr(run_turn_runner, '_finite_viewer_turn', lambda: False)
    monkeypatch.setattr(batch, 'ask_clarify_batch', lambda *a: (_ for _ in ()).throw(AssertionError('batch path used')))
    runner = run_turn_runner.TurnRunner.__new__(run_turn_runner.TurnRunner)
    runner._ctx = SimpleNamespace(inbound_message_id='adm-1', source=SimpleNamespace(platform=Platform.LOCAL))
    asked = []
    runner._ask_clarify_question = lambda question, *a, **k: asked.append(question) or ('blue', True)
    with session_cli_turn.cli_turn_scope('adm-1', {'api_text': 'x'}):
        reply = runner._clarify_callback_sync(QUESTIONS)
    assert asked == ['colour?', 'size?']
    assert reply == {'answers': {'q0': 'blue', 'q1': 'blue'}, 'outcome': 'submitted'}


def test_a_tui_turn_that_asked_for_the_batch_gets_the_batch_panel(monkeypatch):
    """TUI-18: main's Ink TUI (like its classic CLI and Desktop) showed the clarify tool's whole
    question set in one batch panel. A turn whose submitting viewer declares ``clarify_batch`` gets
    the one ``clarify`` request whatever its surface, not one card per question."""
    from gateway import run_turn_progress, run_turn_runner, session_cli_turn
    import gateway.session_clarify_batch as batch
    from gateway.session_policy import SURFACES
    monkeypatch.setattr(run_turn_progress, 'local_viewer_turn', lambda turn: True)
    monkeypatch.setattr('gateway.session_policy.policy_for_source',
                        lambda runner, source: SimpleNamespace(platform=SURFACES['tui']))
    monkeypatch.setattr(run_turn_runner, '_finite_viewer_turn', lambda: False)
    monkeypatch.setattr(batch, 'ask_clarify_batch', lambda turn, qs: {'answers': {'q0': 'red'}, 'outcome': 'submitted'})
    runner = run_turn_runner.TurnRunner.__new__(run_turn_runner.TurnRunner)
    runner._runner = SimpleNamespace()
    runner._ctx = SimpleNamespace(inbound_message_id='adm-1', source=SimpleNamespace(platform=Platform.LOCAL))
    runner._ask_clarify_question = lambda *a, **k: (_ for _ in ()).throw(AssertionError('per-card path used'))
    with session_cli_turn.cli_turn_scope('adm-1', {'clarify_batch': True}):
        assert runner._clarify_callback_sync(QUESTIONS) == {'answers': {'q0': 'red'}, 'outcome': 'submitted'}


def test_clarify_created_with_no_viewer_waits_for_reconnect_replay_and_answers(tmp_path, monkeypatch):
    """#171566: a clarify batch created while no viewer transport is attached stays pending in
    ``open_requests`` so a reconnecting viewer receives it on ``session.resume`` and settles it."""
    import asyncio
    from approval import clarify_gateway
    from gateway.session_clarify_batch import ask_clarify_batch
    from gateway.session_controls import AuthorityConnection
    from gateway.session_server_requests import waiting
    from tests.gateway.test_surface_admission import _authority

    monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: 10)

    async def scenario():
        authority = await _authority(tmp_path, monkeypatch, lambda event: asyncio.sleep(0, result='ok'))
        authority.runner._cached_agent_for = lambda *a, **k: None
        live = authority.sessions['s']
        assert live.event_stream.fanout.transports() == []
        turn = SimpleNamespace(_approval_owner=(authority, 's', 1), _ctx=SimpleNamespace(
            source=SimpleNamespace(platform=Platform.LOCAL),
            agent_holder=[SimpleNamespace(_interrupt_requested=False)]))
        out = {}
        worker = threading.Thread(target=lambda: out.update(ask_clarify_batch(turn, QUESTIONS)), daemon=True)
        worker.start()
        _wait_for(lambda: waiting(live.event_stream, 's', 'clarify'))
        assert worker.is_alive()

        # Reconnect with a viewer that can answer: resume delivers the waiting batch in open_requests.
        viewer = _Peer()
        conn = AuthorityConnection(authority, viewer, {'user_id': 'owner'})
        try:
            resumed = (await conn.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}}))['result']
            [entry] = resumed['open_requests']
            assert entry['method'] == 'clarify'
            assert [q['qid'] for q in entry['params']['questions']] == ['q0', 'q1']
            r1 = await conn.dispatch({'id': 2, 'method': 'clarify.lock',
                                      'params': {'request_id': entry['id'], 'question_id': 'q0', 'answer': 'blue'}})
            assert r1['result'] == {'status': 'ok', 'remaining': ['q1']}
            r2 = await conn.dispatch({'id': 3, 'method': 'clarify.lock',
                                      'params': {'request_id': entry['id'], 'question_id': 'q1', 'answer': 'large'}})
            assert r2['result'] == {'status': 'ok', 'remaining': []}
            await asyncio.to_thread(worker.join, 5)
            assert not worker.is_alive()
            assert out == {'answers': {'q0': 'blue', 'q1': 'large'}, 'outcome': 'submitted'}
            assert not waiting(live.event_stream, 's', 'clarify')
        finally:
            await conn.close()

    asyncio.run(scenario())


def test_bystander_decline_after_zero_viewer_replay_does_not_cancel_clarify(tmp_path, monkeypatch):
    """When a clarify opened with no viewers, a bystander window reconnecting and declining
    (NOT_SHOWN_CODE / -32601) must not settle the card before the real viewer answers."""
    import asyncio
    from approval import clarify_gateway
    from gateway.session_clarify_batch import ask_clarify_batch
    from gateway.session_controls import AuthorityConnection
    from gateway.session_server_requests import waiting
    from tui_gateway.server_requests import NOT_SHOWN_CODE
    from tests.gateway.test_surface_admission import _authority

    monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: 10)

    async def scenario():
        authority = await _authority(tmp_path, monkeypatch, lambda event: asyncio.sleep(0, result='ok'))
        authority.runner._cached_agent_for = lambda *a, **k: None
        live = authority.sessions['s']
        turn = SimpleNamespace(_approval_owner=(authority, 's', 1), _ctx=SimpleNamespace(
            source=SimpleNamespace(platform=Platform.LOCAL),
            agent_holder=[SimpleNamespace(_interrupt_requested=False)]))
        out = {}
        worker = threading.Thread(target=lambda: out.update(ask_clarify_batch(turn, QUESTIONS)), daemon=True)
        worker.start()
        _wait_for(lambda: waiting(live.event_stream, 's', 'clarify'))

        bystander = AuthorityConnection(authority, _Peer(), {'user_id': 'owner'})
        owner = AuthorityConnection(authority, _Peer(), {'user_id': 'owner'})
        try:
            resumed_b = (await bystander.dispatch({'id': 1, 'method': 'session.resume',
                                                   'params': {'session_id': 's'}}))['result']
            [entry] = resumed_b['open_requests']
            await bystander.dispatch({'jsonrpc': '2.0', 'id': entry['id'],
                                      'error': {'code': NOT_SHOWN_CODE, 'message': 'not shown'}})
            assert waiting(live.event_stream, 's', 'clarify')
            assert worker.is_alive()

            resumed_o = (await owner.dispatch({'id': 2, 'method': 'session.resume',
                                               'params': {'session_id': 's'}}))['result']
            assert [r['id'] for r in resumed_o['open_requests']] == [entry['id']]
            await owner.dispatch({'jsonrpc': '2.0', 'id': entry['id'],
                                  'result': {'answers': {'q0': 'red', 'q1': 'small'}, 'outcome': 'submitted'}})
            await asyncio.to_thread(worker.join, 5)
            assert out == {'answers': {'q0': 'red', 'q1': 'small'}, 'outcome': 'submitted'}
        finally:
            await bystander.close()
            await owner.close()

    asyncio.run(scenario())


def test_clarify_with_no_viewer_until_timeout_reports_undelivered_not_timed_out(tmp_path, monkeypatch):
    """If no answerable viewer ever connects before clarify_timeout elapses, report ``undelivered``
    with a notice; if a viewer did receive the replay and never answered, keep ``timed_out``."""
    import asyncio
    from approval import clarify_gateway
    from gateway.session_clarify_batch import ask_clarify_batch
    from gateway.session_controls import AuthorityConnection
    from gateway.session_server_requests import waiting
    from tests.gateway.test_surface_admission import _authority

    monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: 0.3)

    async def scenario():
        authority = await _authority(tmp_path, monkeypatch, lambda event: asyncio.sleep(0, result='ok'))
        authority.runner._cached_agent_for = lambda *a, **k: None
        live = authority.sessions['s']
        turn = SimpleNamespace(_approval_owner=(authority, 's', 1), _ctx=SimpleNamespace(
            source=SimpleNamespace(platform=Platform.LOCAL),
            agent_holder=[SimpleNamespace(_interrupt_requested=False)]))

        # Case 1: no viewer ever connects -> undelivered with notice, cleaned up.
        undelivered = await asyncio.to_thread(ask_clarify_batch, turn, QUESTIONS)
        assert undelivered['answers'] == {}
        assert undelivered['outcome'] == 'undelivered'
        assert undelivered.get('notice')
        assert not waiting(live.event_stream, 's', 'clarify')

        # Case 2: a viewer reconnects via session.resume (receives open_requests) and does not answer -> timed_out.
        out = {}
        worker = threading.Thread(target=lambda: out.update(ask_clarify_batch(turn, QUESTIONS)), daemon=True)
        worker.start()
        _wait_for(lambda: waiting(live.event_stream, 's', 'clarify'))
        conn = AuthorityConnection(authority, _Peer(), {'user_id': 'owner'})
        try:
            resumed = (await conn.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}}))['result']
            assert len(resumed['open_requests']) == 1
            await asyncio.to_thread(worker.join, 5)
            assert out == {'answers': {}, 'outcome': 'timed_out'}
            assert not waiting(live.event_stream, 's', 'clarify')
        finally:
            await conn.close()

    asyncio.run(scenario())


def test_plugin_command_choice_still_fails_fast_with_no_viewer(monkeypatch):
    """Only agent clarify_batch waits without a viewer: plugin slash-command choices keep failing fast."""
    from approval import clarify_gateway
    from gateway.plugin_command_choice import _ask_viewers
    from gateway.session_events import SessionEvents
    monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: 30)
    live = SimpleNamespace(event_stream=SessionEvents())
    started = time.monotonic()
    assert _ask_viewers(live, 's1', 'pick?', ['a', 'b']) is None
    assert time.monotonic() - started < 2


def test_clarify_no_viewer_interrupt_observer_and_closed_peer_edge_cases(tmp_path, monkeypatch):
    """Edge invariants for zero-viewer clarify waits:
    1) interrupting while waiting with zero viewers settles as ``cancelled`` promptly and clears ``_open``;
    2) a read-only ``session:read`` observer calling ``session.events.since``, an already-closed peer left in
       fanout, or a bystander that only declines does not mask ``undelivered`` on timeout (verified end-to-end
       through ``clarify_tool``);
    3) when an initial viewer declines after another viewer received the replay, the replayed viewer still answers."""
    import asyncio
    import json
    from approval import clarify_gateway
    from gateway.session_clarify_batch import ask_clarify_batch
    from gateway.session_controls import AuthorityConnection
    from gateway.session_server_requests import waiting
    from tools.clarify_tool import clarify_tool
    from tui_gateway.server_requests import NOT_SHOWN_CODE
    from tests.gateway.test_surface_admission import _authority

    async def scenario():
        authority = await _authority(tmp_path, monkeypatch, lambda event: asyncio.sleep(0, result='ok'))
        authority.runner._cached_agent_for = lambda *a, **k: None
        live = authority.sessions['s']
        agent = SimpleNamespace(_interrupt_requested=False)
        turn = SimpleNamespace(_approval_owner=(authority, 's', 1), _ctx=SimpleNamespace(
            source=SimpleNamespace(platform=Platform.LOCAL), agent_holder=[agent]))

        # 1) Interrupt while waiting with 0 viewers -> cancelled promptly.
        monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: 30)
        out = {}
        worker = threading.Thread(target=lambda: out.update(ask_clarify_batch(turn, QUESTIONS)), daemon=True)
        started = time.monotonic()
        worker.start()
        _wait_for(lambda: waiting(live.event_stream, 's', 'clarify'))
        agent._interrupt_requested = True
        await asyncio.to_thread(worker.join, 5)
        assert not worker.is_alive() and time.monotonic() - started < 5
        assert out == {'answers': {}, 'outcome': 'cancelled'}
        assert not waiting(live.event_stream, 's', 'clarify')
        agent._interrupt_requested = False

        # 2) Already-closed peer in fanout + read-only observer + declining bystander -> undelivered via clarify_tool.
        monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: 0.4)
        dead = _Peer()
        dead.closed = True
        live.event_stream.fanout.attach(dead)
        observer = AuthorityConnection(authority, _Peer(), {'user_id': 'reader', 'capabilities': ['session:read']})
        bystander = AuthorityConnection(authority, _Peer(), {'user_id': 'owner'})
        tool_out = {}
        tool_worker = threading.Thread(
            target=lambda: tool_out.setdefault('raw', clarify_tool(
                [{'question': 'colour?', 'choices': ['red', 'blue']}],
                callback=lambda qs: ask_clarify_batch(turn, qs))),
            daemon=True,
        )
        try:
            tool_worker.start()
            _wait_for(lambda: waiting(live.event_stream, 's', 'clarify'))
            since_ro = (await observer.dispatch({'id': 1, 'method': 'session.events.since',
                                                 'params': {'session_id': 's', 'last_sequence': 0}}))['result']
            assert len(since_ro['open_requests']) == 1
            resumed_b = (await bystander.dispatch({'id': 2, 'method': 'session.resume',
                                                   'params': {'session_id': 's'}}))['result']
            [entry] = resumed_b['open_requests']
            await bystander.dispatch({'jsonrpc': '2.0', 'id': entry['id'],
                                      'error': {'code': NOT_SHOWN_CODE, 'message': 'not shown'}})
            await asyncio.to_thread(tool_worker.join, 5)
            payload = json.loads(tool_out['raw'])
            assert payload['outcome'] == 'undelivered'
            assert payload.get('notice')
            assert payload['responses'][0]['status'] == 'unanswered'
            assert not waiting(live.event_stream, 's', 'clarify')
        finally:
            live.event_stream.fanout.detach(dead)
            await observer.close()
            await bystander.close()

        # 3) Initial viewer A declines AFTER viewer B received replay -> B still answers.
        monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: 10)
        viewer_a = AuthorityConnection(authority, _Peer(), {'user_id': 'owner'})
        viewer_b = AuthorityConnection(authority, _Peer(), {'user_id': 'owner'})
        out3 = {}
        try:
            await viewer_a.dispatch({'id': 10, 'method': 'session.resume', 'params': {'session_id': 's'}})
            w3 = threading.Thread(target=lambda: out3.update(ask_clarify_batch(turn, QUESTIONS)), daemon=True)
            w3.start()
            _wait_for(lambda: waiting(live.event_stream, 's', 'clarify'))
            resumed_b = (await viewer_b.dispatch({'id': 11, 'method': 'session.resume',
                                                  'params': {'session_id': 's'}}))['result']
            [entry3] = resumed_b['open_requests']
            await viewer_a.dispatch({'jsonrpc': '2.0', 'id': entry3['id'],
                                     'error': {'code': -32601, 'message': 'unsupported'}})
            assert waiting(live.event_stream, 's', 'clarify') and w3.is_alive()
            await viewer_b.dispatch({'jsonrpc': '2.0', 'id': entry3['id'],
                                     'result': {'answers': {'q0': 'blue', 'q1': 'ok'}, 'outcome': 'submitted'}})
            await asyncio.to_thread(w3.join, 5)
            assert out3 == {'answers': {'q0': 'blue', 'q1': 'ok'}, 'outcome': 'submitted'}
        finally:
            await viewer_a.close()
            await viewer_b.close()

    asyncio.run(scenario())


def test_plugin_choice_decline_not_blocked_by_unsubscribed_events_since_reader(tmp_path, monkeypatch):
    """Non-agent replayable prompts (``plugin_command_choice``) keep exact recipient-decline semantics:
    an unsubscribed peer reading ``session.events.since`` must not keep the prompt open after the sole
    subscribed viewer declines."""
    import asyncio
    from approval import clarify_gateway
    from gateway.plugin_command_choice import _ask_viewers
    from gateway.session_controls import AuthorityConnection
    from gateway.session_server_requests import waiting
    from tui_gateway.server_requests import NOT_SHOWN_CODE
    from tests.gateway.test_surface_admission import _authority

    monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: 30)

    async def scenario():
        authority = await _authority(tmp_path, monkeypatch, lambda event: asyncio.sleep(0, result='ok'))
        authority.runner._cached_agent_for = lambda *a, **k: None
        live = authority.sessions['s']
        viewer_a = AuthorityConnection(authority, _Peer(), {'user_id': 'owner'})
        reader_b = AuthorityConnection(authority, _Peer(), {'user_id': 'owner'})
        out = {}
        try:
            await viewer_a.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
            worker = threading.Thread(
                target=lambda: out.setdefault('answer', _ask_viewers(live, 's', 'pick?', ['a', 'b'])),
                daemon=True,
            )
            worker.start()
            _wait_for(lambda: waiting(live.event_stream, 's', 'clarify'))
            since_b = (await reader_b.dispatch({'id': 2, 'method': 'session.events.since',
                                                'params': {'session_id': 's', 'last_sequence': 0}}))['result']
            [entry] = since_b['open_requests']
            # Unsubscribed reader_b cannot settle it, then disconnects.
            lock_b = await reader_b.dispatch({'id': 3, 'method': 'clarify.lock',
                                              'params': {'request_id': entry['id'], 'question_id': 'q0', 'answer': 'a'}})
            assert lock_b['result'] == {'status': 'expired'}
            await reader_b.close()

            started = time.monotonic()
            await viewer_a.dispatch({'jsonrpc': '2.0', 'id': entry['id'],
                                     'error': {'code': NOT_SHOWN_CODE, 'message': 'not shown'}})
            await asyncio.to_thread(worker.join, 5)
            assert not worker.is_alive() and time.monotonic() - started < 5
            assert out['answer'] is None
            assert not waiting(live.event_stream, 's', 'clarify')
        finally:
            await viewer_a.close()
            await reader_b.close()

    asyncio.run(scenario())


def test_unsubscribed_replay_and_presubscribed_readonly_still_settle_undelivered(tmp_path, monkeypatch):
    """Unified ``may_settle`` delivery rule on both creation and replay:
    1) an unsubscribed viewer reading ``session.events.since`` or ``client.hello`` without ``session.resume``
       cannot settle the clarify, so timeout reports ``undelivered``;
    2) a read-only viewer (``session:read`` only) subscribed BEFORE ``ask_clarify_batch`` also cannot
       settle it, so timeout still reports ``undelivered``."""
    import asyncio
    from approval import clarify_gateway
    from gateway.session_clarify_batch import ask_clarify_batch
    from gateway.session_controls import AuthorityConnection
    from gateway.session_server_requests import waiting
    from tests.gateway.test_surface_admission import _authority

    monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: 0.4)

    async def scenario():
        authority = await _authority(tmp_path, monkeypatch, lambda event: asyncio.sleep(0, result='ok'))
        authority.runner._cached_agent_for = lambda *a, **k: None
        live = authority.sessions['s']
        turn = SimpleNamespace(_approval_owner=(authority, 's', 1), _ctx=SimpleNamespace(
            source=SimpleNamespace(platform=Platform.LOCAL),
            agent_holder=[SimpleNamespace(_interrupt_requested=False)]))

        # 1) Unsubscribed viewer with session:respond reads events.since & client.hello (never resumes).
        unsub = AuthorityConnection(authority, _Peer(), {'user_id': 'owner'})
        out1 = {}
        try:
            w1 = threading.Thread(target=lambda: out1.update(ask_clarify_batch(turn, QUESTIONS)), daemon=True)
            w1.start()
            _wait_for(lambda: waiting(live.event_stream, 's', 'clarify'))
            since = (await unsub.dispatch({'id': 1, 'method': 'session.events.since',
                                           'params': {'session_id': 's', 'last_sequence': 0}}))['result']
            hello = (await unsub.dispatch({'id': 2, 'method': 'client.hello',
                                           'params': {'watermarks': {'s': 0}}}))['result']
            assert len(since['open_requests']) == 1 and len(hello['open_requests']) == 1
            rid = since['open_requests'][0]['id']
            assert (await unsub.dispatch({'id': 3, 'method': 'clarify.lock',
                                          'params': {'request_id': rid, 'question_id': 'q0', 'answer': 'red'}}))['result'] == {'status': 'expired'}
            await asyncio.to_thread(w1.join, 5)
            assert out1['outcome'] == 'undelivered' and out1.get('notice')
            assert not waiting(live.event_stream, 's', 'clarify')
        finally:
            await unsub.close()

        # 2) Read-only viewer subscribed BEFORE ask_clarify_batch starts.
        readonly = AuthorityConnection(authority, _Peer(), {'user_id': 'reader', 'capabilities': ['session:read']})
        out2 = {}
        try:
            await readonly.dispatch({'id': 10, 'method': 'session.resume', 'params': {'session_id': 's'}})
            assert readonly.transport in live.event_stream.fanout.transports()
            w2 = threading.Thread(target=lambda: out2.update(ask_clarify_batch(turn, QUESTIONS)), daemon=True)
            w2.start()
            _wait_for(lambda: waiting(live.event_stream, 's', 'clarify'))
            await asyncio.to_thread(w2.join, 5)
            assert out2['outcome'] == 'undelivered' and out2.get('notice')
            assert not waiting(live.event_stream, 's', 'clarify')
        finally:
            await readonly.close()

    asyncio.run(scenario())


def test_repeated_reconnects_do_not_retain_closed_transports_during_unlimited_wait(tmp_path, monkeypatch):
    """With clarify_timeout=0 (unlimited wait), repeated resume -> close (and decline -> close)
    cycles must release every detached transport immediately while the clarify is still open,
    and still preserve whether a non-declining viewer saw the card before disconnecting."""
    import asyncio
    import gc
    import weakref
    from approval import clarify_gateway
    from gateway.session_clarify_batch import ask_clarify_batch
    from gateway.session_controls import AuthorityConnection
    from gateway.session_server_requests import waiting
    from tui_gateway.server_requests import NOT_SHOWN_CODE
    from tests.gateway.test_surface_admission import _authority

    async def scenario():
        authority = await _authority(tmp_path, monkeypatch, lambda event: asyncio.sleep(0, result='ok'))
        authority.runner._cached_agent_for = lambda *a, **k: None
        live = authority.sessions['s']
        agent = SimpleNamespace(_interrupt_requested=False)
        turn = SimpleNamespace(_approval_owner=(authority, 's', 1), _ctx=SimpleNamespace(
            source=SimpleNamespace(platform=Platform.LOCAL), agent_holder=[agent]))

        # 1) Unlimited wait (timeout=0): 12 resume -> close cycles (half with decline), GC before interrupt.
        monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: 0)
        out = {}
        worker = threading.Thread(target=lambda: out.update(ask_clarify_batch(turn, QUESTIONS)), daemon=True)
        worker.start()
        _wait_for(lambda: waiting(live.event_stream, 's', 'clarify'))
        refs = []
        try:
            for i in range(12):
                peer = _Peer()
                refs.append(weakref.ref(peer))
                conn = AuthorityConnection(authority, peer, {'user_id': 'owner'})
                resumed = (await conn.dispatch({'id': i + 1, 'method': 'session.resume',
                                                'params': {'session_id': 's'}}))['result']
                [entry] = resumed['open_requests']
                if i % 2 == 0:
                    await conn.dispatch({'jsonrpc': '2.0', 'id': entry['id'],
                                         'error': {'code': NOT_SHOWN_CODE, 'message': 'not shown'}})
                await conn.close()
                del conn, peer
            gc.collect()
            assert sum(r() is not None for r in refs) == 0
            assert waiting(live.event_stream, 's', 'clarify')
        finally:
            agent._interrupt_requested = True
            await asyncio.to_thread(worker.join, 5)
        assert out == {'answers': {}, 'outcome': 'cancelled'}
        agent._interrupt_requested = False

        # 2) Bystander resumes, declines, and closes -> GC'd, and timeout still reports undelivered.
        monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: 0.4)
        out2 = {}
        w2 = threading.Thread(target=lambda: out2.update(ask_clarify_batch(turn, QUESTIONS)), daemon=True)
        w2.start()
        _wait_for(lambda: waiting(live.event_stream, 's', 'clarify'))
        b_peer = _Peer()
        b_ref = weakref.ref(b_peer)
        b_conn = AuthorityConnection(authority, b_peer, {'user_id': 'owner'})
        b_resumed = (await b_conn.dispatch({'id': 20, 'method': 'session.resume',
                                            'params': {'session_id': 's'}}))['result']
        await b_conn.dispatch({'jsonrpc': '2.0', 'id': b_resumed['open_requests'][0]['id'],
                               'error': {'code': NOT_SHOWN_CODE, 'message': 'not shown'}})
        await b_conn.close()
        del b_conn, b_peer
        gc.collect()
        assert b_ref() is None
        await asyncio.to_thread(w2.join, 5)
        assert out2['outcome'] == 'undelivered' and out2.get('notice')

        # 3) Answerable viewer resumes, does NOT decline, and closes -> GC'd, timeout keeps timed_out.
        out3 = {}
        w3 = threading.Thread(target=lambda: out3.update(ask_clarify_batch(turn, QUESTIONS)), daemon=True)
        w3.start()
        _wait_for(lambda: waiting(live.event_stream, 's', 'clarify'))
        v_peer = _Peer()
        v_ref = weakref.ref(v_peer)
        v_conn = AuthorityConnection(authority, v_peer, {'user_id': 'owner'})
        v_resumed = (await v_conn.dispatch({'id': 30, 'method': 'session.resume',
                                            'params': {'session_id': 's'}}))['result']
        assert len(v_resumed['open_requests']) == 1
        await v_conn.close()
        del v_conn, v_peer
        gc.collect()
        assert v_ref() is None
        await asyncio.to_thread(w3.join, 5)
        assert out3 == {'answers': {}, 'outcome': 'timed_out'}

    asyncio.run(scenario())


def test_concurrent_overflow_and_init_detach_do_not_deadlock_or_retain_viewer(tmp_path, monkeypatch):
    """``session_server_requests._lock`` stays a leaf lock (never nests ``fanout._lock``):
    1) concurrent fanout overflow (``fanout._lock -> _retire_overflowed -> forget_viewer -> _lock``)
       and ``ask_clarify_batch`` creation complete without deadlocking and release the overflowed peer;
    2) a ``forget_viewer`` landing while ``_ask`` samples initial transports excludes that peer from
       ``pending.answerable`` / ``pending.recipients`` so it is neither retained nor falsely marked delivered."""
    import asyncio
    import gc
    import weakref
    from approval import clarify_gateway
    from gateway import session_server_requests as ssr
    from gateway.session_clarify_batch import ask_clarify_batch
    from gateway.session_controls import AuthorityConnection
    from tests.gateway.test_surface_admission import _authority

    async def scenario():
        authority = await _authority(tmp_path, monkeypatch, lambda event: asyncio.sleep(0, result='ok'))
        authority.runner._cached_agent_for = lambda *a, **k: None
        live = authority.sessions['s']
        agent = SimpleNamespace(_interrupt_requested=False)
        turn = SimpleNamespace(_approval_owner=(authority, 's', 1), _ctx=SimpleNamespace(
            source=SimpleNamespace(platform=Platform.LOCAL), agent_holder=[agent]))

        # 1) Deterministic overflow under fanout._lock racing _ask: zero AB-BA deadlock.
        monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: 0.25)
        stalled = threading.Event()
        in_overflow = threading.Event()
        transports_entered = threading.Event()

        class _SlowPeer(_Peer):
            def write(self, frame):
                stalled.wait(2.0)
                return super().write(frame)

        slow = _SlowPeer()
        slow_ref = weakref.ref(slow)
        conn = AuthorityConnection(authority, slow, {'user_id': 'owner'})
        await conn.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
        orig_max_pending = live.event_stream.fanout._MAX_PENDING_FRAMES
        live.event_stream.fanout._MAX_PENDING_FRAMES = 2
        orig_overflow = live.event_stream.on_overflow
        orig_transports = live.event_stream.fanout.transports

        def delayed_overflow(transport):
            in_overflow.set()
            transports_entered.wait(0.5)
            return orig_overflow(transport)

        def signaled_transports():
            transports_entered.set()
            return orig_transports()

        live.event_stream.on_overflow = delayed_overflow
        monkeypatch.setattr(live.event_stream.fanout, 'transports', signaled_transports)

        def publisher():
            for idx in range(10):
                live.event_stream.publish('s', {'i': idx}, event_type='message.delta')

        def asker():
            in_overflow.wait(2.0)
            ssr.ask_viewer(live.event_stream, 's', 'sudo', {}, cancelled=lambda: True, timeout=0.05)
            ssr.ask_viewer_result(live.event_stream, 's', 'clarify', {'questions': QUESTIONS},
                                  cancelled=lambda: True, timeout=0.05, qids=['q0', 'q1'],
                                  wait_for_viewer=True)
            ssr.ask_viewer_result(live.event_stream, 's', 'clarify', {'questions': QUESTIONS},
                                  cancelled=lambda: True, timeout=0.05, qids=['q0', 'q1'],
                                  wait_for_viewer=True, authority=authority)

        t_pub = threading.Thread(target=publisher, daemon=True)
        t_ask = threading.Thread(target=asker, daemon=True)
        t_pub.start()
        t_ask.start()
        await asyncio.to_thread(t_pub.join, 5)
        await asyncio.to_thread(t_ask.join, 5)
        stalled.set()
        assert in_overflow.is_set() and transports_entered.is_set()
        assert not t_pub.is_alive() and not t_ask.is_alive()
        monkeypatch.setattr(live.event_stream.fanout, 'transports', orig_transports)
        live.event_stream.on_overflow = orig_overflow
        live.event_stream.fanout._MAX_PENDING_FRAMES = orig_max_pending
        await conn.close()
        del conn, slow
        _wait_for(lambda: (gc.collect(), slow_ref() is None)[1])

        # 2) Concurrent detach between sampling initial_answerable and storing it under _lock.
        monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: 0.6)
        racing = _Peer()
        racing_ref = weakref.ref(racing)
        r_conn = AuthorityConnection(authority, racing, {'user_id': 'owner'})
        await r_conn.dispatch({'id': 2, 'method': 'session.resume', 'params': {'session_id': 's'}})
        orig_sample = ssr._answerable_transports
        fired = False

        def sample_then_detach(auth, sid, events):
            nonlocal fired
            sampled = orig_sample(auth, sid, events)
            if not fired:
                fired = True
                target = racing_ref()
                assert target is not None and target in sampled
                ssr.forget_viewer(events, sid, target)
            return sampled

        monkeypatch.setattr(ssr, '_answerable_transports', sample_then_detach)
        out = {}
        w = threading.Thread(target=lambda: out.update(ask_clarify_batch(turn, QUESTIONS)), daemon=True)
        w.start()
        _wait_for(lambda: fired and ssr.waiting(live.event_stream, 's', 'clarify'))
        monkeypatch.setattr(ssr, '_answerable_transports', orig_sample)
        await r_conn.close()
        del r_conn, racing
        _wait_for(lambda: (gc.collect(), racing_ref() is None)[1])
        assert w.is_alive()
        await asyncio.to_thread(w.join, 5)
        assert out['outcome'] == 'undelivered' and out.get('notice')

        # 3) Reloading viewer + bystander decline: prompt stays alive and reloading peer is freed.
        monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: 5.0)
        reloading = _Peer()
        reloading_ref = weakref.ref(reloading)
        bystander = _Peer()
        c_reload = AuthorityConnection(authority, reloading, {'user_id': 'owner'})
        c_bystander = AuthorityConnection(authority, bystander, {'user_id': 'owner'})
        await c_reload.dispatch({'id': 3, 'method': 'session.resume', 'params': {'session_id': 's'}})
        await c_bystander.dispatch({'id': 4, 'method': 'session.resume', 'params': {'session_id': 's'}})
        out3 = {}
        w3 = threading.Thread(target=lambda: out3.update(ask_clarify_batch(turn, QUESTIONS)), daemon=True)
        w3.start()
        _wait_for(lambda: any(f.get('method') == 'clarify' for f in bystander.frames))
        req_id = next(f['id'] for f in bystander.frames if f.get('method') == 'clarify')
        await c_reload.close()
        del c_reload, reloading
        _wait_for(lambda: (gc.collect(), reloading_ref() is None)[1])
        await c_bystander.dispatch({'id': req_id, 'error': {'code': ssr.NOT_SHOWN_CODE, 'message': 'not shown'}})
        await asyncio.sleep(0)
        assert ssr.waiting(live.event_stream, 's', 'clarify') and w3.is_alive()
        rejoined = _Peer()
        c_rejoin = AuthorityConnection(authority, rejoined, {'user_id': 'owner'})
        snap = await c_rejoin.dispatch({'id': 5, 'method': 'session.resume', 'params': {'session_id': 's'}})
        assert [r['id'] for r in snap['result']['open_requests']] == [req_id]
        for idx, (qid, ans) in enumerate([('q0', 'Postgres'), ('q1', 'Yes')], start=6):
            r = await c_rejoin.dispatch({
                'id': idx, 'method': 'clarify.lock',
                'params': {'request_id': req_id, 'question_id': qid, 'answer': ans},
            })
            assert 'result' in r
        await asyncio.to_thread(w3.join, 5)
        assert out3 == {'answers': {'q0': 'Postgres', 'q1': 'Yes'}, 'outcome': 'submitted'}
        await c_bystander.close()
        await c_rejoin.close()

    asyncio.run(scenario())

