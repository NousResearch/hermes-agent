"""A firer's gateway attach that fails before anything is sent is retried; nothing after it is."""
import asyncio
import json
import threading
from contextlib import asynccontextmanager

import pytest
from websockets.asyncio import client
from websockets.asyncio.server import serve

import utils
from cron import cancellation, executions, jobs, scheduler, scheduler_authority
from cron.scheduler_authority import CronExecutionUnknown, run_canonical_job
from gateway import session_cron
from hermes_cli import gateway_client
from tests.cron.test_cron_recovery import _owner


@pytest.fixture(autouse=True)
def no_retry_delay(monkeypatch):
    monkeypatch.setattr(scheduler_authority, 'ATTACH_RETRY_DELAYS', (0.0, 0.0), raising=False)


class Peer:
    """A gateway that admits the run and reports it terminal on the first status poll."""

    def __init__(self, submit_error=None):
        self.calls = []
        self.submit_error = submit_error

    async def rpc(self, method, **params):
        self.calls.append(method)
        if method == 'cron.recover':
            marker = scheduler_authority.journal_path(params['job_id'], params['request_id']).with_suffix('.pregate')
            return {'status': 'missing', 'consumes_prepared': marker.read_text(encoding='utf-8')}
        if method == 'cron.submit':
            if self.submit_error is not None:
                raise self.submit_error
            return {'session_id': 'cron-fire', 'admission_id': 'admit'}
        return {'status': 'terminal', 'result': [True, 'document', 'answer', None]}


def gateway(monkeypatch, failures, peer):
    """``connect_gateway`` that raises each of ``failures`` on successive attaches, then yields ``peer``."""
    attaches = []
    pending = list(failures)

    @asynccontextmanager
    async def connect():
        attaches.append('attach')
        if pending:
            raise pending.pop(0)
        yield peer

    monkeypatch.setattr(gateway_client, 'connect_gateway', connect)
    return attaches


def connection_failed():
    """What ``connect_gateway`` raises when the WebSocket open times out."""
    try:
        raise gateway_client.GatewayClientError('Gateway connection failed; no local fallback') from TimeoutError()
    except gateway_client.GatewayClientError as exc:
        return exc


def test_ticket_timeouts_are_retried_and_the_run_is_submitted_once(monkeypatch):
    peer = Peer()
    attaches = gateway(monkeypatch, [TimeoutError('timed out'), TimeoutError('timed out')], peer)
    assert run_canonical_job({'id': 'job'}, execution_id='fire') == (True, 'document', 'answer', None)
    assert len(attaches) == 3
    assert peer.calls == ['cron.submit', 'cron.status']


def test_websocket_open_failure_is_retried(monkeypatch):
    peer = Peer()
    attaches = gateway(monkeypatch, [connection_failed()], peer)
    assert run_canonical_job({'id': 'job'}, execution_id='fire')[0] is True
    assert len(attaches) == 2
    assert peer.calls.count('cron.submit') == 1


def test_exhausted_retries_fail_without_blaming_the_model(monkeypatch):
    from cron.scheduler import _summarize_cron_failure_for_delivery
    from cron.scheduler_failure_copy import classify_cron_failure_reason
    from hermes_constants import get_hermes_home
    peer = Peer()
    attaches = gateway(monkeypatch, [TimeoutError('timed out')] * 3, peer)
    ok, _output, _response, error = run_canonical_job({'id': 'job'}, execution_id='fire')
    assert ok is False and len(attaches) == 3 and peer.calls == []
    assert error == ('Gateway did not answer before the run was sent (TimeoutError, 3 attempts); '
                     'the job was not started')
    # Nothing was journaled: the run was never sent, so there is nothing to reconcile.
    assert not list((get_hermes_home() / 'cron' / 'admissions').glob('*.json'))
    assert classify_cron_failure_reason(error) != 'timeout'
    notice = _summarize_cron_failure_for_delivery({'id': 'job', 'name': 'report'}, error)
    assert 'AI model service' not in notice and 'hermes fallback' not in notice


def test_a_definite_gateway_verdict_is_not_retried(monkeypatch):
    refusal = gateway_client.GatewayUnavailableError('Gateway draining: restart', 'draining', 'restart')
    refusal.__cause__ = TimeoutError()
    attaches = gateway(monkeypatch, [refusal], Peer())
    ok, _output, _response, error = run_canonical_job({'id': 'job'}, execution_id='fire')
    assert ok is False and len(attaches) == 1
    assert 'draining' in error


def test_a_failure_after_submit_was_sent_is_never_retried(monkeypatch):
    peer = Peer(submit_error=TimeoutError())
    attaches = gateway(monkeypatch, [], peer)
    with pytest.raises(CronExecutionUnknown):
        run_canonical_job({'id': 'job'}, execution_id='fire')
    assert len(attaches) == 1
    assert peer.calls == ['cron.submit']


@pytest.mark.asyncio
async def test_failing_pregate_is_not_an_attach_failure(monkeypatch):
    # Use the real connect_gateway: it wraps OSError from inside its context, not just from open.
    peer = Peer()
    checks = []

    def pregate():
        checks.append('run')
        raise OSError('script unavailable')

    async def owner(ws):
        async for raw in ws:
            frame = json.loads(raw)
            result = await peer.rpc(frame['method'], **frame['params'])
            await ws.send(json.dumps({'id': frame['id'], 'result': result}))

    async with serve(owner, '127.0.0.1', 0) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setenv('HERMES_TUI_GATEWAY_URL', f'ws://127.0.0.1:{port}')
        ok, _, _, error = await asyncio.to_thread(run_canonical_job, {'id': 'job'}, execution_id='fire', pregate=pregate)
    assert checks == ['run']
    assert peer.calls == ['cron.recover']
    assert not ok and 'script unavailable' in error and 'Gateway' not in error


def test_interrupted_ticket_reply_is_retried(monkeypatch):
    peer = Peer()
    attaches = gateway(monkeypatch, [gateway_client.GatewayControlInterrupted('closed')], peer)
    assert run_canonical_job({'id': 'job'}, execution_id='fire')[0] is True
    assert len(attaches) == 2 and peer.calls == ['cron.submit', 'cron.status']


@pytest.mark.parametrize('error', [gateway_client.GatewayClientError('Invalid gateway bootstrap response'),
                                   PermissionError('access denied')])
def test_a_malformed_reply_or_denial_is_final(monkeypatch, error):
    peer = Peer()
    attaches = gateway(monkeypatch, [error], peer)
    ok, _, _, detail = run_canonical_job({'id': 'job'}, execution_id='fire')
    assert not ok and str(error) in detail
    assert len(attaches) == 1 and not peer.calls


def test_recovered_attach_can_still_suppress_a_fire(monkeypatch):
    peer = Peer()
    attaches = gateway(monkeypatch, [ConnectionRefusedError()], peer)
    suppressed = (True, 'no change', '', None)
    result = run_canonical_job({'id': 'job'}, execution_id='fire', pregate=lambda: (suppressed, None))
    assert result == suppressed
    assert len(attaches) == 2 and peer.calls == ['cron.recover']
    journal = scheduler_authority.journal_path('job', 'fire')
    assert not journal.exists() and not journal.with_suffix('.pregate').exists()


@pytest.fixture
def cron_authority(tmp_path, monkeypatch):
    monkeypatch.delenv('INVOCATION_ID', raising=False)
    authority, db = _owner(tmp_path, monkeypatch)  # real admission store, no model scheduling
    with jobs.use_cron_store(tmp_path), db:
        yield authority, db


@pytest.mark.asyncio
@pytest.mark.parametrize('stop_at', ['backoff', 'transport', 'reattach', 'cron.recover', 'recovered', 'cron.submit'])
async def test_cancel_during_attach_retry(tmp_path, monkeypatch, cron_authority, stop_at):
    """A final 'cancelled' can hide a monitor that ran and an admission cancelled too late."""
    authority, db = cron_authority
    script = tmp_path / 'scripts' / 'monitor.py'
    script.parent.mkdir(exist_ok=True)
    script.write_text('from pathlib import Path\nPath(__file__).with_suffix(".ran").touch()\nprint("change")\n')
    job = jobs.create_job(prompt='report', monitor_script=script.name, schedule='every 1h', deliver='local')
    recovered = stop_at == 'recovered'
    if recovered:
        job['execution_id'] = executions.create_execution(job['id'], source='test')['id']
        await session_cron.operation(authority, 'submit', {
            'job_id': job['id'], 'request_id': job['execution_id'], 'extra_prompt': None})
    opens, calls = [], []
    transport = threading.Event()
    during_wait = stop_at in ('backoff', 'transport')
    dial = client.connect

    def cancel():
        cancellation.request_cancel(job['execution_id'], reason='operator asked')

    @asynccontextmanager
    async def connect(*args, **kwargs):
        opens.append('open')
        if len(opens) == 1:
            if during_wait:
                asyncio.get_running_loop().call_soon(transport.set if stop_at == 'transport' else cancel)
            raise TimeoutError()
        async with dial(*args, **kwargs) as ws:
            if stop_at == 'reattach':
                cancel()
            yield ws

    async def owner(ws):
        async for raw in ws:
            frame = json.loads(raw)
            method = frame['method']
            calls.append(method)
            result = await session_cron.operation(authority, method.removeprefix('cron.'), frame['params'])
            if stop_at == method or (recovered and method == 'cron.recover'):
                cancel()
            await ws.send(json.dumps({'id': frame['id'], 'result': result}))
            if method == 'cron.status':  # a missed cancel must fail, not poll the parked queue forever
                return

    monkeypatch.setattr(client, 'connect', connect)
    if during_wait:
        monkeypatch.setattr(scheduler_authority, 'ATTACH_RETRY_DELAYS', (2.0,))
    async with serve(owner, '127.0.0.1', 0) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setenv('HERMES_TUI_GATEWAY_URL', f'ws://127.0.0.1:{port}')
        assert await asyncio.to_thread(scheduler.run_one_job, job, cancel_event=transport)

    fire = job['execution_id']
    if stop_at == 'transport':
        assert transport.is_set()
    else:
        row = executions.get_execution(fire)
        assert (row['status'], row['error']) == ('cancelled', 'operator asked')
    journal = scheduler_authority.journal_path(job['id'], fire)
    assert not journal.with_suffix('.pregate').exists()
    admissions = db.admissions.match()
    ran = script.with_suffix('.ran').exists()
    if recovered or stop_at == 'cron.submit':  # cancellation belongs to the owner of this admission
        assert len(admissions) == 1 and admissions[0].outcome == 'cancelled'
        if recovered:
            assert not ran and calls == ['cron.recover', 'cron.cancel', 'cron.status']
        else:
            assert ran and calls == ['cron.recover', 'cron.submit', 'cron.cancel', 'cron.status']
    else:
        assert (ran, len(admissions), journal.exists()) == (False, 0, False)
        assert calls == (['cron.recover'] if stop_at == 'cron.recover' else [])
        assert len(opens) == (1 if during_wait else 2)


@pytest.mark.parametrize('stop_at', ['gate', 'journal'])
def test_cancel_before_send_does_not_leave_a_pending_fire(monkeypatch, stop_at):
    peer = Peer()
    gateway(monkeypatch, [TimeoutError()], peer)
    stop = threading.Event()
    journal = scheduler_authority.journal_path('job', 'fire')
    writes = []
    write = utils.atomic_json_write

    def save(path, *args, **kwargs):
        write(path, *args, **kwargs)
        if path == journal:
            writes.append(path)
            if stop_at == 'journal':
                stop.set()

    def gate():
        if stop_at == 'gate':
            stop.set()
        return None, {}

    monkeypatch.setattr(utils, 'atomic_json_write', save)
    ok, _, _, error = run_canonical_job({'id': 'job'}, execution_id='fire', pregate=gate, cancel_event=stop)
    assert stop.is_set() and peer.calls == ['cron.recover']
    assert not ok and 'cancel' in error.lower()
    assert writes == ([journal] if stop_at == 'journal' else [])
    assert not journal.exists()


@pytest.mark.parametrize('cancelled', [False, True])
def test_an_uncertain_fire_does_not_get_fresh_attach_retries(monkeypatch, cancelled):
    peer = Peer(submit_error=TimeoutError())
    gateway(monkeypatch, [], peer)
    with pytest.raises(CronExecutionUnknown):
        run_canonical_job({'id': 'job'}, execution_id='fire')
    journal = scheduler_authority.journal_path('job', 'fire')
    pending = journal.read_bytes()
    stop = threading.Event()
    if cancelled:
        stop.set()
    attaches = gateway(monkeypatch, [TimeoutError()], peer)
    with pytest.raises(CronExecutionUnknown):
        run_canonical_job({'id': 'job'}, execution_id='fire', cancel_event=stop)
    assert len(attaches) == 1 and peer.calls == ['cron.submit']
    assert journal.read_bytes() == pending


def test_a_booked_fire_is_never_described_as_not_started(monkeypatch):
    peer = Peer()
    attaches = gateway(monkeypatch, [TimeoutError('ticket')], peer)
    ok, _, _, error = run_canonical_job({'id': 'job'}, execution_id='fire', booked=(True, '', '', None))
    assert not ok and 'ticket' in error and 'not started' not in error
    assert len(attaches) == 1 and not peer.calls
