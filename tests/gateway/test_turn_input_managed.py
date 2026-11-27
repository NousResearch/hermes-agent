"""Real worker execution/channel -> validated owner publication of persisted input rows."""
import io
from contextvars import copy_context
import threading
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from agent import managed_worker as worker
from agent.turn_input import publish_turn_input, turn_input_sink
from gateway.session_authority import SessionAuthority
from gateway.session_events import SessionEvents
from gateway.session_managed_worker import _accept_input_or_ready_frame
from tests.agent import test_synthetic_turn_display_kind as synthetic
from tests.fixtures.storage_read import conversation
from tests.gateway.test_managed_turn_contract import assignment


@pytest.fixture
def input_agent_db():
    yield from synthetic.agent_db.__wrapped__()


@pytest.fixture
def worker_io(monkeypatch):
    """Replace process controls, remote owner RPC and model IO, not the input transport."""
    class Store:
        def __init__(self, *args): pass
        def get_messages_as_conversation(self, sid): return []
        def flush_token_counts(self): pass
        def finish(self): pass
        def close(self): pass

    class Controls:
        def __init__(self, *args):
            self.stopped = threading.Event()
            self.finish = threading.Event()
            self.finish.set()
        def approval(self, data): pytest.fail('unexpected approval')
        def clarify(self, questions): pytest.fail('unexpected question')

    monkeypatch.setattr(worker, 'bind_worker_policy', lambda frame: None)
    monkeypatch.setattr(worker, 'discover_profile_mcp', lambda policy: None)
    monkeypatch.setattr(worker, 'retire_agent', lambda agent: None)
    monkeypatch.setattr(worker, 'WorkerControls', Controls)
    monkeypatch.setattr('agent.runtime_session_store.WorkerRPC',
                        lambda home: lambda *a, **k: {'owner_epoch': 1})
    monkeypatch.setattr('agent.runtime_session_store.RuntimeSessionStore', Store)
    monkeypatch.setattr('tools.process_registry.process_registry.recover_from_checkpoint', lambda: None)
    monkeypatch.setattr('agent.title_generator.wait_for_title_upgrades', lambda: None)


def _owner():
    events = SessionEvents()
    frames = []
    events.observers.add(lambda frame: frames.append(frame['params']))
    authority = SimpleNamespace(sessions={'sid': SimpleNamespace(event_stream=events)}, executing={'sid': 7})
    authority.publish_execution = lambda *args: SessionAuthority.publish_execution(authority, *args)
    return authority, events, frames


@pytest.mark.parametrize('kind,metadata', [
    ('internal_notification', {}),
    ('internal_notification', {'completion_admission': 'recorded-note'}),
    ('hidden', {}), ('process_complete', {}), (None, {}),
])
def test_worker_execute_forwards_persisted_marker_before_text_and_restores_scope(
        tmp_path, monkeypatch, input_agent_db, worker_io, kind, metadata):
    core, db, sid = input_agent_db
    frame, _ = assignment(tmp_path, monkeypatch)
    writes = []

    def make_agent(**options):
        def run_conversation(text, **kwargs):
            synthetic._build(core, user_message=text,
                             persist_user_display_kind=kind if not writes else None,
                             persist_user_display_metadata=metadata if not writes else {})
            writes.append([r for r in conversation(db, sid) if r['role'] == 'user'][-1])
            options['stream_delta_callback']('reply')
            return {'final_response': 'reply'}
        core.run_conversation = run_conversation
        return core

    monkeypatch.setattr('run_agent.AIAgent', make_agent)
    outside = []
    channels = []
    def execute_and_probe(stream):
        worker.execute(frame, worker.WorkerChannel(stream))
        publish_turn_input({'role': 'user', 'display_kind': 'auto_continue'}, owner=core)

    with turn_input_sink(outside.append, owner=core):
        for _ in range(2):
            stream = io.BytesIO()
            # execute owns a fresh process in production; isolate its runtime ContextVars.
            copy_context().run(execute_and_probe, stream)
            stream.seek(0)
            channels.append([worker.read_frame(stream) for _ in range(5)])
            assert stream.read() == b''
        publish_turn_input({'role': 'user', 'display_kind': 'auto_continue'}, owner=core)
    publish_turn_input({'role': 'user', 'display_kind': 'hidden'}, owner=core)

    authority, events, received = _owner()
    try:
        for row, frames in zip(writes, channels):
            assert [f['type'] for f in frames] == ['ready', 'input', 'delta', 'result', 'finished']
            marker = frames[1]
            assert marker['input_id']
            assert marker['input_row'] == {
                'role': row['role'], 'display_kind': row.get('display_kind'),
                'completion_admission': bool((row.get('display_metadata') or {}).get('completion_admission'))}
            assert _accept_input_or_ready_frame(
                authority, SimpleNamespace(session_id='sid'), {'generation': 7}, frame['scope'], marker)
            authority.publish_execution('sid', 7, 'message.delta', {'text': frames[2]['text']})
        assert [f['payload'].get('text') for f in received] == [None, 'reply', None, 'reply']
        assert received[0]['payload']['input_row'] == channels[0][1]['input_row']
        assert received[2]['payload']['input_row']['display_kind'] is None
        assert channels[0][1]['input_id'] != channels[1][1]['input_id']
        # An otherwise valid late worker marker cannot cross a retired generation.
        authority.executing['sid'] = 8
        assert _accept_input_or_ready_frame(
            authority, SimpleNamespace(session_id='sid'), {'generation': 7}, frame['scope'], channels[0][1])
        assert len(received) == 4
        assert len(outside) == 3
        assert {p['input_row']['display_kind'] for p in outside} == {'auto_continue'}
    finally:
        events.release()


@pytest.mark.parametrize('projection', [
    {'input_id': 123, 'input_row': {'role': 'user', 'display_kind': None, 'completion_admission': False}},
    {'input_id': 'input', 'input_row': ['not', 'a', 'row']},
    {'input_id': 'input', 'input_row': {'role': 'user', 'display_kind': None, 'completion_admission': False,
                                    'content': 'private model-facing input'}},
])
def test_owner_rejects_invalid_input_before_publishing(projection):
    authority, events, received = _owner()
    try:
        with pytest.raises(ValidationError):
            _accept_input_or_ready_frame(authority, SimpleNamespace(session_id='sid'),
                                         {'generation': 7}, {'pid': 123}, {'type': 'input', 'input_row_id': None, **projection})
        assert received == []
    finally:
        events.release()
