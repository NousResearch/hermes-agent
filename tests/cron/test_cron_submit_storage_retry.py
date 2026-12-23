"""A definite storage refusal must not lose a fire that was never admitted."""
import asyncio
from contextlib import asynccontextmanager, closing
import json
import sqlite3
import threading

import pytest

from cron import jobs, scheduler_authority
from gateway import session_cron
from hermes_cli import gateway_client
from tests.cron.test_cron_recovery import _owner


_PARAMS = {'job_id': 'job', 'request_id': 'fire', 'extra_prompt': None}
_RECEIPT = {'session_id': 'session', 'admission_id': 'admission'}
_RESULT = [True, 'document', 'answer', None]


class _Peer:
    def __init__(self, failures, recover=None, cancel=None):
        self.failures = iter(failures)
        self.recover = recover if recover is not None else {'status': 'missing'}
        self.cancel = cancel
        self.calls = []

    async def rpc(self, method, **params):
        self.calls.append((method, params))
        if method == 'cron.submit':
            error = next(self.failures, None)
            if error is not None:
                raise error
            return _RECEIPT
        if method == 'cron.recover':
            if self.cancel is not None:
                self.cancel.set()
            if isinstance(self.recover, Exception):
                raise self.recover
            return self.recover
        assert method == 'cron.status'
        return {'status': 'terminal', 'result': _RESULT}


def _run(peer, monkeypatch, *, cancel=None):
    @asynccontextmanager
    async def connected():
        yield peer

    monkeypatch.setattr(gateway_client, 'connect_gateway', connected)
    result = scheduler_authority.run_canonical_job(
        {'id': 'job'}, execution_id='fire', cancel_event=cancel)
    journal = json.loads(scheduler_authority.journal_path('job', 'fire').read_text())
    return result, journal


def _storage_error():
    return gateway_client.GatewayRPCError('storage_unavailable', code=5001)


def test_retries_storage_refusal_only_after_missing_with_same_identity(monkeypatch):
    peer = _Peer([_storage_error()])
    result, journal = _run(peer, monkeypatch)
    assert result == tuple(_RESULT)
    assert peer.calls == [
        ('cron.submit', _PARAMS), ('cron.recover', _PARAMS),
        ('cron.submit', _PARAMS), ('cron.status', _RECEIPT),
    ]
    assert journal['receipt'] == _RECEIPT
    assert 'refusal' not in journal


def test_storage_retry_is_bounded(monkeypatch):
    peer = _Peer([_storage_error() for _ in range(8)])
    result, journal = _run(peer, monkeypatch)
    assert result[0] is False
    assert [name for name, _ in peer.calls] == ['cron.submit', 'cron.recover'] * 4
    assert all(params == _PARAMS for _, params in peer.calls)
    assert journal['receipt'] is None and journal['refusal'] == list(result)


@pytest.mark.parametrize('error', [
    gateway_client.GatewayRPCError('invalid_params', code=4001),
    gateway_client.GatewayRPCError('storage_unavailable', code=5001, data={'cause': 'disk_full'}),
])
def test_definite_non_retryable_refusal_is_booked_immediately(monkeypatch, error):
    peer = _Peer([error])
    result, journal = _run(peer, monkeypatch)
    assert result[0] is False
    assert peer.calls == [('cron.submit', _PARAMS), ('cron.recover', _PARAMS)]
    assert journal['refusal'] == list(result)


def test_admitted_fire_is_observed_instead_of_retried(monkeypatch):
    peer = _Peer([_storage_error()], recover={'status': 'queued', **_RECEIPT})
    result, journal = _run(peer, monkeypatch)
    assert result == tuple(_RESULT)
    assert peer.calls == [
        ('cron.submit', _PARAMS), ('cron.recover', _PARAMS), ('cron.status', _RECEIPT),
    ]
    assert journal['receipt'] == _RECEIPT


@pytest.mark.parametrize('peer, calls', [
    (_Peer([gateway_client.GatewayClientError('disconnected')]), ['cron.submit']),
    (_Peer([_storage_error()], recover=gateway_client.GatewayClientError('disconnected')),
     ['cron.submit', 'cron.recover']),
    (_Peer([_storage_error()], recover={'status': 'unknown'}), ['cron.submit', 'cron.recover']),
])
def test_ambiguous_admission_is_never_retried(monkeypatch, peer, calls):
    with pytest.raises(scheduler_authority.CronExecutionUnknown):
        _run(peer, monkeypatch)
    assert [name for name, _ in peer.calls] == calls


def test_cancelled_fire_is_not_retried(monkeypatch):
    cancel = threading.Event()
    peer = _Peer([_storage_error()], cancel=cancel)
    result, _journal = _run(peer, monkeypatch, cancel=cancel)
    assert result[0] is False
    assert peer.calls == [('cron.submit', _PARAMS), ('cron.recover', _PARAMS)]


def test_cancelled_during_backoff_is_not_retried(monkeypatch):
    cancel = threading.Event()
    peer = _Peer([_storage_error()])

    async def wait(_delay):
        cancel.set()

    monkeypatch.setattr(scheduler_authority.asyncio, 'sleep', wait)
    result, _journal = _run(peer, monkeypatch, cancel=cancel)
    assert result[0] is False
    assert cancel.is_set()
    assert peer.calls == [('cron.submit', _PARAMS), ('cron.recover', _PARAMS)]


def test_local_owner_retries_a_real_sqlite_lock_once(tmp_path, monkeypatch):
    from persistence.sqlite._holder import StoreHolder

    with jobs.use_cron_store(tmp_path / 'cron'):
        job = jobs.create_job(prompt='report', schedule='every 1h', deliver='local')
        authority, db = _owner(tmp_path, monkeypatch)
        monkeypatch.setattr(StoreHolder, '_WRITE_PATIENCE_S', 0.01)
        real = session_cron.operation
        calls = []
        with closing(sqlite3.connect(tmp_path / 'state.db', timeout=0)) as lock:
            lock.execute('BEGIN IMMEDIATE')

            async def operation(owner, name, params):
                calls.append(name)
                if name == 'submit' and calls.count('submit') == 1:
                    try:
                        return await real(owner, name, params)
                    finally:
                        lock.rollback()
                receipt = await real(owner, name, params)
                if name == 'submit':
                    row = db.admissions.claim(epoch=authority.epoch, session_id=receipt['session_id'])
                    db.admissions.settle(
                        epoch=authority.epoch, admission_id=row.admission_id,
                        generation=row.generation, outcome='completed',
                        result={'result': {'cron_result': _RESULT}, 'usage': {}})
                return receipt

            monkeypatch.setattr(session_cron, 'operation', operation)

            async def probe():
                session_cron.bind_owner(authority)
                try:
                    return await asyncio.to_thread(
                        scheduler_authority.run_canonical_job, jobs.get_job(job['id']), execution_id='fire')
                finally:
                    session_cron.unbind_owner(authority)

            try:
                result = asyncio.run(probe())
                assert result == tuple(_RESULT)
                assert calls == ['submit', 'recover', 'submit', 'status']
                assert lock.execute('SELECT COUNT(*) FROM session_admissions').fetchone()[0] == 1
            finally:
                db.close()
