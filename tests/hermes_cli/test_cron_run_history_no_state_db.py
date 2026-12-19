"""Run history for a script-only job on a fresh profile that has no state.db (#171393).

Script-only (no_agent) fires never write a session, so a profile whose only jobs are scripts
may never create state.db. Its run history lives in the output docs and the execution ledger;
the missing session store must read as "no agent sessions", not a 503. A store that exists but
cannot be read, and a job no profile holds, must still fail loudly.
"""
from zoneinfo import ZoneInfo

import pytest
from fastapi import HTTPException

import hermes_cli.web_routers.cron as cron_routes
import hermes_time
from cron import executions, jobs
from cron.execution_identity import enter_cron_execution, exit_cron_execution


@pytest.fixture()
def fresh_home(tmp_path, monkeypatch):
    """A default profile with cron state but no state.db."""
    from hermes_cli import profiles

    home = tmp_path / '.hermes'
    (home / 'cron').mkdir(parents=True)
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setattr(profiles, '_get_default_hermes_home', lambda: home)
    monkeypatch.setattr(profiles, '_get_profiles_root', lambda: home / 'profiles')
    utc = ZoneInfo('UTC')
    monkeypatch.setattr(hermes_time, 'get_timezone', lambda: utc)
    monkeypatch.setattr(cron_routes, '_get_timezone', lambda: utc)
    return home


def _script_job_with_two_fires():
    """One fire that wrote its output doc and one that failed before writing any."""
    job = jobs.create_job(prompt=None, schedule='every 1h', script='probe.sh', no_agent=True,
                          deliver='local')['id']
    done = executions.create_execution(job, source='test')['id']
    record = executions.mark_execution_running(done)
    token = enter_cron_execution({'id': job}, done, record)  # as the scheduler binds a fire
    try:
        jobs.save_job_output(job, '# Cron Job: probe\n\nprobe ok\n')
    finally:
        exit_cron_execution(token)
    executions.finish_execution(done, success=True)
    failed = executions.create_execution(job, source='test')['id']
    executions.mark_execution_running(failed)
    executions.finish_execution(failed, success=False, error='script_failed')
    return job


def _runs(job):
    return cron_routes._list_cron_job_runs_sync(job, profile='default', limit=20)['runs']


def test_script_only_history_reads_without_a_session_store(fresh_home):
    job = _script_job_with_two_fires()
    assert not (fresh_home / 'state.db').exists()

    runs = _runs(job)

    assert [r['source'] for r in runs] == ['cron_output', 'cron_output'], runs
    by_outcome = {r['title'].split(' ')[0]: r for r in runs}
    assert by_outcome.keys() == {'COMPLETED', 'FAILED'}, runs
    assert 'probe ok' in (by_outcome['COMPLETED']['preview'] or ''), runs
    assert 'script_failed' in by_outcome['FAILED']['title'], runs
    assert not (fresh_home / 'state.db').exists()  # browsing never creates the store


@pytest.mark.parametrize('store', ['corrupt', 'unreadable', 'unknown_job'])
def test_an_unusable_store_or_unknown_job_still_refuses(fresh_home, store):
    job = _script_job_with_two_fires()
    if store == 'corrupt':
        (fresh_home / 'state.db').write_bytes(b'not a sqlite image' * 64)
    elif store == 'unreadable':
        (fresh_home / 'state.db').mkdir()  # exists, but no store can be opened from it
    else:
        job = 'no-such-job'

    with pytest.raises(HTTPException) as caught:
        _runs(job)

    assert caught.value.status_code == 503
