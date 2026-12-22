"""Receipt recovery: a ``missing`` admission is a definite non-admission (booked failed, never a
pause), and a verified terminal receipt lifts the pause its own ``CronExecutionUnknown`` caused."""
from contextlib import asynccontextmanager
import json

import pytest

from cron import executions, jobs, scheduler, scheduler_authority
from cron.pause_state import HELD_BY_PAUSE_ALL
from hermes_cli import gateway_client


def _peer(monkeypatch, answer):
    class Peer:
        async def rpc(self, method, **params):
            return answer(method)

    @asynccontextmanager
    async def connected():
        yield Peer()
    monkeypatch.setattr(gateway_client, 'connect_gateway', connected)


def _foreign_journal(job, fire):
    with executions._transaction() as conn:
        conn.execute('UPDATE executions SET process_id=?,pid=? WHERE id=?', ('old-owner', 999999, fire))
    journal = scheduler_authority.journal_path(job['id'], fire)
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(json.dumps({'params': {'job_id': job['id'], 'request_id': fire, 'extra_prompt': None},
                                   'receipt': None}))
    return journal


def test_missing_admission_is_booked_failed_not_paused(tmp_path, monkeypatch):
    """The firer died after writing its journal but before the owner admitted the fire."""
    _peer(monkeypatch, lambda method: {'status': 'missing', 'result': None})
    with jobs.use_cron_store(tmp_path / 'cron'):
        job = jobs.create_job(prompt='report', schedule='every 1h', deliver='local')
        fire = executions.create_execution(job['id'], source='test')['id']
        executions.mark_execution_running(fire)
        journal = _foreign_journal(job, fire)
        scheduler_authority.reconcile_pending()
        saved = jobs.get_job(job['id'])
        assert saved['state'] != 'paused' and saved['enabled'] is True
        assert saved['last_status'] == 'error'
        assert executions.get_execution(fire)['status'] == 'failed'
        assert not journal.exists()


def _unknown_fire(monkeypatch, job, fire):
    """The firer journals the fire, then loses its observer: CronExecutionUnknown pauses the job."""
    journal = scheduler_authority.journal_path(job['id'], fire)

    def run_job(job, **kwargs):
        journal.parent.mkdir(parents=True, exist_ok=True)
        journal.write_text(json.dumps({'params': {'job_id': job['id'], 'request_id': fire,
                                                  'extra_prompt': None}, 'receipt': None}))
        raise scheduler_authority.CronExecutionUnknown('Cron execution unverified: observer dropped')
    monkeypatch.setattr(scheduler, 'run_job', run_job)
    assert scheduler._run_one_job_body(dict(jobs.get_job(job['id']), execution_id=fire)) is False
    assert jobs.get_job(job['id'])['state'] == 'paused'
    return journal


def test_terminal_receipt_lifts_the_unknown_pause_it_caused(tmp_path, monkeypatch):
    """Once the owner's receipt proves the run terminal, the recurring schedule resumes by itself;
    an operator's own later pause is never lifted by a receipt."""
    with jobs.use_cron_store(tmp_path / 'cron'):
        job = jobs.create_job(prompt='report', schedule='every 1h', deliver='local')
        fire = executions.create_execution(job['id'], source='test')['id']
        journal = _unknown_fire(monkeypatch, job, fire)
        _peer(monkeypatch, lambda method: {'status': 'terminal', 'job': job,
                                           'result': [True, 'document', 'answer', None]})
        scheduler_authority.reconcile_pending()
        saved = jobs.get_job(job['id'])
        assert (saved['state'], saved['enabled'], saved['paused_reason']) == ('scheduled', True, None)
        assert executions.get_execution(fire)['status'] == 'completed'
        assert not journal.exists()

        second = executions.create_execution(job['id'], source='test')['id']
        _unknown_fire(monkeypatch, job, second)
        jobs.resume_job(job['id'])
        jobs.pause_job(job['id'], reason='operator hold')
        scheduler_authority.reconcile_pending()
        assert jobs.get_job(job['id'])['paused_reason'] == 'operator hold'


@pytest.mark.parametrize('bulk', [False, True])
def test_a_receipt_never_lifts_a_block_on_a_broken_job(tmp_path, monkeypatch, bulk):
    """A job found unrunnable while its last run is unconfirmed stays paused once that run is
    confirmed, and resume all leaves it, whether or not pause all held it meanwhile."""
    from cron.pause_all import pause_all, resume_all
    from cron.scheduler_prompt import _block_and_pause_job

    with jobs.use_cron_store(tmp_path / 'cron'):
        job = jobs.create_job(prompt='report', schedule='every 1h', deliver='local')
        fire = executions.create_execution(job['id'], source='test')['id']
        journal = _unknown_fire(monkeypatch, job, fire)
        if bulk:
            assert len(pause_all().held) == 1
        _block_and_pause_job(job['id'], 'report', 'blocked config')
        _peer(monkeypatch, lambda method: {'status': 'terminal', 'job': job,
                                           'result': [True, 'document', 'answer', None]})
        scheduler_authority.reconcile_pending()
        assert not journal.exists() and not resume_all().resumed
        saved = jobs.get_job(job['id'])
        assert (saved['enabled'], saved['paused_reason']) == (False, 'Auto-paused by scheduler: blocked config')


def test_pause_all_between_receipt_bookkeeping_and_lift(tmp_path):
    from cron.pause_all import PAUSE_ALL_REASON, pause_all, resume_all
    from cron.scheduler_bookkeeping import finish_completed_run

    with jobs.use_cron_store(tmp_path / 'cron'):
        job = jobs.create_job(prompt='report', schedule='every 1h', deliver='local')
        fire = executions.create_execution(job['id'], source='test')['id']
        executions.mark_execution_running(fire)
        journal = _foreign_journal(job, fire)
        scheduler_authority.pause_for_unknown(job['id'], fire, 'unconfirmed')
        assert not resume_all().pending  # before pause all, confirmation alone would resume it
        delivery = scheduler._RunDelivery(dict(job, execution_id=fire), True, None)
        assert finish_completed_run(delivery, None, fire, recovered=True)
        assert journal.exists()
        assert len(pause_all().held) == 1
        # Restart between terminal bookkeeping and lifting the uncertainty pause.
        scheduler_authority.reconcile_pending()
        assert not journal.exists()
        assert jobs.get_job(job['id'])['paused_reason'] == PAUSE_ALL_REASON
        assert len(resume_all().resumed) == 1


def test_reconcile_hands_unknown_runs_to_pause_all_in_either_order(tmp_path, monkeypatch):
    """Through reconcile_pending: an unknown run settled under pause all, whichever came first,
    returns to pause all's hold (a second resume all resumes it); one the user resumed meanwhile
    stays on with no stale hold mark."""
    from cron.pause_all import PAUSE_ALL_REASON, pause_all, resume_all

    status = {'value': 'unknown'}
    created = {}

    class Peer:
        async def rpc(self, method, **params):
            if status['value'] == 'unknown':
                return {'status': 'unknown', 'result': None}
            return {'status': 'terminal', 'job': created[params['job_id']],
                    'result': [True, 'document', 'answer', None]}

    @asynccontextmanager
    async def connected():
        yield Peer()
    monkeypatch.setattr(gateway_client, 'connect_gateway', connected)
    with jobs.use_cron_store(tmp_path / 'cron'):
        for name in ('before', 'after', 'resumed'):
            created[name] = jobs.create_job(prompt='report', schedule='every 1h', deliver='local', name=name)
        ids = {name: job['id'] for name, job in created.items()}
        created = {job['id']: job for job in created.values()}
        fires = {name: executions.create_execution(ids[name], source='test')['id'] for name in ids}
        # 'before' and 'resumed': the firer's unknown pause lands first, then pause all.
        for name in ('before', 'resumed'):
            _unknown_fire(monkeypatch, jobs.get_job(ids[name]), fires[name])
        held = pause_all()
        assert sorted(j['name'] for j in held.held) == ['before', 'resumed']
        # 'after': pause all first, then reconcile itself records the unknown pause.
        executions.mark_execution_running(fires['after'])
        _foreign_journal(jobs.get_job(ids['after']), fires['after'])
        scheduler_authority.reconcile_pending()
        assert jobs.get_job(ids['after'])['paused_reason'] != PAUSE_ALL_REASON
        result = resume_all()
        assert not result.resumed and sorted(j['name'] for j in result.pending) == ['after', 'before', 'resumed']
        jobs.resume_job(ids['resumed'])

        status['value'] = 'terminal'
        scheduler_authority.reconcile_pending()
        states = {name: (jobs.get_job(i)['enabled'], jobs.get_job(i)['paused_reason']) for name, i in ids.items()}
        assert states == {'before': (False, PAUSE_ALL_REASON), 'after': (False, PAUSE_ALL_REASON),
                          'resumed': (True, None)}
        assert all(HELD_BY_PAUSE_ALL not in jobs.get_job(i) for i in ids.values())
        assert sorted(j['name'] for j in resume_all().resumed) == ['after', 'before']
