"""A re-adopted worker's first dial can time out while the new owner still imports its socket
handler. Nothing was sent, so the detached store retries that write; the plain store does not."""

import json
import queue
import threading
from types import SimpleNamespace

import pytest

import websockets.sync.client as ws_client

from agent import runtime_session_store
from agent.managed_worker_detach import channel as managed_worker_detach
from hermes_cli import gateway_client, gateway_runtime, gateway_runtime_discovery
from agent.managed_worker_detach.channel import DetachedRPC
from agent.runtime_session_store import WorkerRPC

PARAMS = dict(execution_id='fixture', epoch=7, generation=3, sequence=37, operation='transcript.append',
              payload={'messages': [{'role': 'assistant', 'content': 'fixture'}]})


class _Socket:
    def __init__(self, sent, result):
        self.sent, self.result, self.replies = sent, result, queue.SimpleQueue()

    def send(self, raw):
        frame = json.loads(raw)
        self.sent.append(frame)
        self.replies.put(json.dumps({'jsonrpc': '2.0', 'id': frame['id'], 'result': self.result}))

    def recv(self):
        return self.replies.get()

    def close(self):
        pass


@pytest.fixture
def owner(monkeypatch, tmp_path):
    """Real WorkerRPC._connection with discovery, identify, ticket and the dial controlled."""
    dials, sent = [], []
    endpoint = SimpleNamespace(name='fixture')
    monkeypatch.setattr(gateway_runtime, 'discover_gateway_endpoint',
                        lambda home, timeout: SimpleNamespace(state='ready', endpoint=endpoint))
    monkeypatch.setattr(gateway_runtime, 'control_home_for', lambda home, ep: home)
    monkeypatch.setattr(gateway_runtime_discovery, 'query_identify', lambda home, timeout: {'pid': -1})
    monkeypatch.setattr(gateway_client, '_session_ticket', lambda home, ep, purpose: f'ticket-{len(dials)}')
    monkeypatch.setattr(gateway_client, 'gateway_ws_target', lambda ep, ticket: ('ws://fixture/api/ws', ['p']))
    state = SimpleNamespace(home=tmp_path, dials=dials, sent=sent, failures=[], result={'count': 1})

    def connect(url, **kwargs):
        dials.append(kwargs['open_timeout'])
        if state.failures:
            raise state.failures.pop(0)
        return _Socket(sent, state.result)

    monkeypatch.setattr(ws_client, 'connect', connect)
    monkeypatch.setattr(managed_worker_detach.time, 'sleep', lambda seconds: None)
    return state


def _detached(owner, *, reattached_at):
    channel = SimpleNamespace(lock=threading.RLock(), epoch=8, attachments=1, orphaned=False,
                              reattached_at=reattached_at, await_reattach=lambda seen: False)
    return DetachedRPC(WorkerRPC(owner.home), channel)


@pytest.mark.parametrize('error', [TimeoutError('timed out while waiting for handshake response'),
                                   ConnectionRefusedError(111, 'refused')])
def test_pre_send_dial_failure_after_reattach_is_retried_once_sent(owner, error):
    owner.failures.append(error)
    detached = _detached(owner, reattached_at=managed_worker_detach.time.monotonic())
    assert detached('worker.persist', **PARAMS) == {'count': 1}
    assert len(owner.dials) == 2
    assert [frame['params'] for frame in owner.sent] == [PARAMS | {'epoch': 8}]


def test_pre_send_dial_failure_without_reattach_window_stays_terminal(owner):
    owner.failures.append(TimeoutError('timed out while waiting for handshake response'))
    detached = _detached(owner, reattached_at=None)
    with pytest.raises(runtime_session_store.WorkerOwnerUnreachable):
        detached('worker.persist', **PARAMS)
    assert len(owner.dials) == 1 and owner.sent == []


_PRE_DIAL = {'identify': (gateway_runtime_discovery, 'query_identify', {'pid': -1}),
             'ticket': (gateway_client, '_session_ticket', 'ticket')}


def _owner_vanishes_at(monkeypatch, stage, error, channel=None):
    """The old owner's control socket is gone when the dial reaches *stage*; its successor then
    reattaches the control channel at epoch 2."""
    module, name, answer = _PRE_DIAL[stage]
    pending = [error]

    def vanished(*args, **kwargs):
        if pending:
            if channel is not None:
                with channel.lock:
                    channel.attachments, channel.epoch = 2, 2
            raise pending.pop()
        return answer

    monkeypatch.setattr(module, name, vanished)


@pytest.mark.parametrize('stage', ['identify', 'ticket'])
@pytest.mark.parametrize('error', [ConnectionRefusedError(111, 'refused'), FileNotFoundError(2, 'gone')])
def test_adoption_is_retried_when_the_owner_vanishes_before_identify_or_ticket(owner, monkeypatch, stage, error):
    """No worker RPC was sent yet, so a confirmed successor gets the one adoption retry, not an unknown turn."""
    from agent.managed_worker import _adopt_worker
    channel = SimpleNamespace(lock=threading.RLock(), epoch=1, attachments=1, orphaned=False, reattached_at=None)
    channel.await_reattach = lambda seen: channel.attachments > seen
    _owner_vanishes_at(monkeypatch, stage, error, channel)
    owner.result = {'owner_epoch': 2}
    scope = {'session_id': 's', 'execution_id': 'admission-worker:a', 'generation': 3, 'epoch': 1}
    assert _adopt_worker(DetachedRPC(WorkerRPC(owner.home), channel), scope, channel) == {'owner_epoch': 2}
    assert scope['epoch'] == 2
    assert [frame['method'] for frame in owner.sent] == ['worker.adopt']


_CUT_REPLY = {'identify': gateway_runtime_discovery.DiscoveryError('incomplete_control_response'),
              'ticket': gateway_client.GatewayControlInterrupted('Invalid gateway bootstrap response')}


@pytest.mark.parametrize('stage', ['identify', 'ticket'])
def test_adoption_is_retried_when_the_owner_exits_after_reading_identify_or_ticket(owner, monkeypatch, stage):
    """The old owner read the request and exited before replying: still nothing was sent, so a
    confirmed successor gets the one adoption retry instead of an unknown turn with no model call."""
    from agent.managed_worker import _adopt_worker
    channel = SimpleNamespace(lock=threading.RLock(), epoch=1, attachments=1, orphaned=False, reattached_at=None)
    channel.await_reattach = lambda seen: channel.attachments > seen
    _owner_vanishes_at(monkeypatch, stage, _CUT_REPLY[stage], channel)
    owner.result = {'owner_epoch': 2}
    scope = {'session_id': 's', 'execution_id': 'admission-worker:a', 'generation': 3, 'epoch': 1}
    assert _adopt_worker(DetachedRPC(WorkerRPC(owner.home), channel), scope, channel) == {'owner_epoch': 2}
    assert [frame['method'] for frame in owner.sent] == ['worker.adopt']


@pytest.mark.parametrize(('stage', 'error'), [
    ('identify', gateway_runtime_discovery.DiscoveryError('invalid_control_response')),
    ('ticket', gateway_client.GatewayClientError('Invalid gateway bootstrap response'))])
def test_a_malformed_control_reply_does_not_retry_adoption(owner, monkeypatch, stage, error):
    """A reply that arrived but is wrong is not a vanished owner: adoption fails with it."""
    from agent.managed_worker import _adopt_worker
    channel = SimpleNamespace(lock=threading.RLock(), epoch=1, attachments=1, orphaned=False, reattached_at=None)
    channel.await_reattach = lambda seen: channel.attachments > seen
    _owner_vanishes_at(monkeypatch, stage, error, channel)
    scope = {'session_id': 's', 'execution_id': 'admission-worker:a', 'generation': 3, 'epoch': 1}
    with pytest.raises(type(error)):
        _adopt_worker(DetachedRPC(WorkerRPC(owner.home), channel), scope, channel)
    assert owner.sent == []


@pytest.mark.parametrize('stage', ['identify', 'ticket'])
def test_plain_store_keeps_the_original_pre_dial_error(owner, monkeypatch, stage):
    _owner_vanishes_at(monkeypatch, stage, ConnectionRefusedError(111, 'refused'))
    with pytest.raises(ConnectionRefusedError):
        WorkerRPC(owner.home)('worker.persist', **PARAMS)
    assert owner.sent == []


@pytest.mark.parametrize('stage', ['identify', 'ticket'])
def test_plain_store_keeps_a_cut_control_reply(owner, monkeypatch, stage):
    _owner_vanishes_at(monkeypatch, stage, _CUT_REPLY[stage])
    with pytest.raises(type(_CUT_REPLY[stage])):
        WorkerRPC(owner.home)('worker.persist', **PARAMS)
    assert owner.sent == []


def test_plain_store_keeps_the_original_dial_error(owner):
    owner.failures.append(TimeoutError('timed out while waiting for handshake response'))
    with pytest.raises(TimeoutError, match='handshake response'):
        WorkerRPC(owner.home)('worker.persist', **PARAMS)
    assert owner.sent == []
