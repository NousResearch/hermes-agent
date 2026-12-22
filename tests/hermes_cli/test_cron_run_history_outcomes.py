"""Run history says what each attempt actually did, including attempts whose owner died.

These drive the real unified-runtime producer (``gateway/session_cron.py`` via
``tests/fakes/cron_owner.py``) over SQLite, the real execution ledger and its dead-owner sweep,
and read back through the real ``/api/cron/jobs/{id}/runs`` route in a temp default profile.
"""
import subprocess
import sys
from zoneinfo import ZoneInfo

import pytest

import hermes_cli.web_routers.cron as cron_routes
import hermes_time
from cron import executions, jobs
from persistence_assembly import close_stores_under
from tests.fakes.cron_owner import admit_fire, cron_owner
from tests.fixtures.storage_seed import seed_messages


@pytest.fixture()
def owner(tmp_path, monkeypatch):
    from hermes_cli import profiles

    home = tmp_path / '.hermes'
    (home / 'cron').mkdir(parents=True)
    monkeypatch.setattr(profiles, '_get_default_hermes_home', lambda: home)
    monkeypatch.setattr(profiles, '_get_profiles_root', lambda: home / 'profiles')
    authority = cron_owner(home, monkeypatch)
    utc = ZoneInfo('UTC')
    monkeypatch.setattr(hermes_time, 'get_timezone', lambda: utc)
    monkeypatch.setattr(cron_routes, '_get_timezone', lambda: utc)
    yield authority
    close_stores_under(home)


def _owner_died(execution_id):
    """The attempt's owner process exits without a terminal receipt (a killed gateway)."""
    gone = subprocess.Popen([sys.executable, '-c', ''])
    gone.wait()
    with executions._transaction() as conn:
        conn.execute("UPDATE executions SET process_id='gone', pid=?, process_started_at=NULL WHERE id=?",
                     (gone.pid, execution_id))


def _runs(job_id, **query):
    return cron_routes._list_cron_job_runs_sync(job_id, profile='default', limit=20, **query)['runs']


@pytest.mark.asyncio
async def test_an_interrupted_attempt_opens_only_a_real_transcript_and_never_reruns(owner):
    job = jobs.create_job(prompt='check the inbox', schedule='every 1h', deliver='local')['id']
    # Killed after the final answer was written but before the run was filed.
    session_id, written = await admit_fire(owner, job, running=True)
    seed_messages(owner.persistence, session_id, {'role': 'assistant', 'content': 'Two urgent emails flagged.'})
    _owner_died(written)
    # Killed again on the next fire, before any transcript existed.
    blank = executions.create_execution(job, source='test')['id']
    executions.mark_execution_running(blank)
    _owner_died(blank)
    # The ledger discovers the interruption on a later startup, not at run time.
    claimed = '2025-04-01T23:30:00+00:00'
    with executions._transaction() as conn:
        conn.execute('UPDATE executions SET claimed_at=? WHERE id=?', (claimed, blank))

    assert executions.recover_interrupted_executions() == 2

    rows = {row.get('cron_execution_id') or row['id']: row for row in _runs(job)}
    transcript = rows[written]
    assert (transcript['id'], transcript['source'], transcript['scheduler_owned']) == (session_id, 'cron', False)
    assert transcript['execution_outcome'] == {'status': 'unknown'}
    [orphan] = [row for key, row in rows.items() if key != written]
    # No chat behind it: a non-session row that says why, never a session id to open.
    assert orphan['source'] == 'cron_output'
    assert orphan['started_at'] == cron_routes._iso_to_epoch(claimed)
    assert orphan['title'].startswith('UNKNOWN · ')
    assert 'whether side effects ran is unknown' in orphan['preview']
    # Neither attempt is re-executed: no new attempt, and the job is not due again.
    assert len(executions.list_executions(job_id=job)) == 2
    assert job not in {due['id'] for due in jobs.get_due_jobs()}


async def _finished_fire(owner, job, answer, **verdict):
    session_id, execution_id = await admit_fire(owner, job, running=True)
    if answer is not None:
        seed_messages(owner.persistence, session_id, {'role': 'assistant', 'content': answer})
    executions.finish_execution(execution_id, success=verdict.pop('success', True), **verdict)
    return execution_id


@pytest.mark.asyncio
async def test_run_history_shows_the_result_and_keeps_delivery_apart_from_execution(owner):
    job = jobs.create_job(prompt='watch the deploy', schedule='every 1h', deliver='local')['id']
    sent = await _finished_fire(owner, job, 'Deploy finished: 3 files changed.', delivery_outcome='delivered')
    quiet = await _finished_fire(owner, job, '[SILENT]', delivery_outcome='suppressed')
    unsent = await _finished_fire(owner, job, 'Report ready.', delivery_outcome='failed')
    blank = await _finished_fire(owner, job, None, success=False, error='model refused')

    rows = {row.get('cron_execution_id'): row for row in _runs(job)}
    assert rows[sent]['result'] == {'state': 'output', 'excerpt': 'Deploy finished: 3 files changed.'}
    assert rows[quiet]['result'] == {'state': 'silent', 'excerpt': None}
    # The run itself succeeded; only the send failed, and its output is still readable.
    assert rows[unsent]['execution_outcome'] == {'status': 'completed', 'delivery_outcome': 'failed'}
    assert rows[unsent]['result'] == {'state': 'output', 'excerpt': 'Report ready.'}
    # The prompt is never passed off as a result.
    assert rows[blank]['result'] == {'state': 'missing', 'excerpt': None}


@pytest.mark.asyncio
async def test_outcome_filter_finds_an_old_delivery_failure_and_cancel_leaves_success_alone(owner):
    job = jobs.create_job(prompt='send the digest', schedule='every 1h', deliver='local')['id']
    unsent = await _finished_fire(owner, job, 'Digest.', delivery_outcome='failed')
    good = [await _finished_fire(owner, job, f'Digest {n}.', delivery_outcome='delivered') for n in range(3)]
    stopped = await _finished_fire(owner, job, None, success=False, cancelled=True, error='stopped by user')

    def ids(outcome, limit=2):
        runs = cron_routes._list_cron_job_runs_sync(job, profile='default', limit=limit, outcome=outcome)['runs']
        return [row.get('cron_execution_id') for row in runs]

    assert ids('delivery_failed') == [unsent]
    assert ids('cancelled') == [stopped]
    # Execution and delivery are separate facets: the unsent run still ran successfully.
    assert ids('succeeded', limit=20) == [*reversed(good), unsent]
    assert ids('failed') == []
    with pytest.raises(cron_routes.HTTPException) as refused:
        ids('bogus')
    assert refused.value.status_code == 400
