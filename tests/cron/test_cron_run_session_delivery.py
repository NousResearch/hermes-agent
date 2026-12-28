"""An agent cron result is delivered naming the run's own session, so a channel that keeps a
transcript per delivery (mobile push) links the run instead of creating a second session
with the same text. Regression for #165500."""
import asyncio
import json
import threading
from contextlib import asynccontextmanager
from unittest.mock import patch

import pytest

from cron import executions, jobs, scheduler, scheduler_authority
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.session_context import get_session_env, scoped_current_session_id
from hermes_cli import gateway_client


def _peer(monkeypatch, call):
    class Peer:
        async def rpc(self, method, **params):
            return call(method, params)

    @asynccontextmanager
    async def connected():
        yield Peer()
    monkeypatch.setattr(gateway_client, 'connect_gateway', connected)


def test_canonical_run_records_its_session_for_delivery(monkeypatch):
    _peer(monkeypatch, lambda method, params: (
        {'session_id': 'local-run', 'admission_id': 'admit'} if method == 'cron.submit'
        else {'status': 'terminal', 'result': [True, 'document', 'answer', None]}))
    job = {'id': 'job'}
    scheduler_authority.run_canonical_job(job, execution_id='fire')
    assert job['_run_session_id'] == 'local-run'


def test_recovered_run_records_its_session_for_delivery(tmp_path, monkeypatch):
    with jobs.use_cron_store(tmp_path / 'cron'):
        job = jobs.create_job(prompt='report', schedule='every 1h', deliver='local')
        fire = executions.create_execution(job['id'], source='test')['id']
        with executions._transaction() as conn:  # a firer that died before its tail
            conn.execute('UPDATE executions SET process_id=?,pid=? WHERE id=?', ('old-owner', 999999, fire))
        journal = scheduler_authority.journal_path(job['id'], fire)
        journal.parent.mkdir(parents=True, exist_ok=True)
        journal.write_text(json.dumps({'params': {'job_id': job['id'], 'request_id': fire, 'extra_prompt': None},
                                       'receipt': None}))
        _peer(monkeypatch, lambda method, params: {'status': 'terminal', 'job': job, 'session_id': 'local-run',
                                                   'result': [True, 'document', 'answer', None]})
        delivered = []
        monkeypatch.setattr(scheduler, '_save_compose_deliver', lambda d, *a, **k: delivered.append(d.job))
        scheduler_authority.reconcile_pending()
    assert [j.get('_run_session_id') for j in delivered] == ['local-run']


class _Adapter:
    def __init__(self):
        self.sent = []

    async def send(self, chat_id, content, metadata=None, **_kw):
        self.sent.append((get_session_env('HERMES_SESSION_ID'), (metadata or {}).get('session_id')))
        return SendResult(success=True, message_id='m1')

    async def send_document(self, **kwargs):
        self.media_session = get_session_env('HERMES_SESSION_ID')
        return SendResult(success=True, message_id='m2')


@pytest.mark.parametrize('job_extra, for_failure, expected', [
    ({'_run_session_id': 'local-run'}, False, 'local-run'),
    ({'_run_session_id': 'local-run'}, True, None),  # a failure notice is not the run's own text
    ({}, False, None),  # no_agent jobs have no run session: the channel keeps its own transcript
])
def test_live_delivery_names_the_run_session(job_extra, for_failure, expected, tmp_path):
    report = tmp_path / 'report.pdf'
    report.touch()
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    adapter = _Adapter()
    config = GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(enabled=True)})
    try:
        with scoped_current_session_id('asking'), patch('gateway.config.load_gateway_config', return_value=config):
            error = scheduler._deliver_result(
                {'id': 'j1', 'name': 'Report', 'deliver': 'discord:123', **job_extra}, f'the report\nMEDIA:{report}',
                adapters={Platform.DISCORD: adapter}, loop=loop, for_failure=for_failure)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)
        loop.close()
    assert error is None
    assert adapter.sent == [('', expected)]
    assert adapter.media_session == ''
