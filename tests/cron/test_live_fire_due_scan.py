"""A directly woken recurring owner must survive ticks in another process."""

import json
import os
import selectors
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from cron import executions, jobs
from cron.constants import FIRE_CLAIM_TTL_SECONDS


_OWNER = """
import json, sys
from datetime import datetime
from cron import jobs, executions
owner = None
execution_id = None
for line in sys.stdin:
    command = json.loads(line)
    jobs._hermes_now = lambda: datetime.fromisoformat(command['now'])
    if command['op'] == 'claim':
        claimed = jobs.claim_job_for_fire(command['id'], return_job=True)
        owner = claimed['fire_claim']['by']
        execution_id = executions.create_execution(command['id'], source='test-direct')['id']
        executions.mark_execution_running(execution_id)
        result = {'owner': owner, 'execution_id': execution_id}
    elif command['op'] == 'heartbeat':
        result = jobs.heartbeat_fire_claim(command['id'], expected_owner=owner)
    elif command['op'] == 'finish':
        result = jobs.mark_job_run(command['id'], success=True, expected_fire_owner=owner)
        executions.finish_execution(execution_id, success=True)
    print(json.dumps(result), flush=True)
"""


@pytest.fixture
def clock(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path))
    now = [datetime.now(UTC).replace(microsecond=0)]
    monkeypatch.setattr(jobs, '_hermes_now', lambda: now[0])
    return now


@pytest.fixture
def owner_process(clock, tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), HERMES_HOME=str(tmp_path))
    # No installed checkout or live profile state in this child's import path.
    root = str(Path(jobs.__file__).resolve().parents[1])
    child = subprocess.Popen(
        [sys.executable, '-u', '-c', _OWNER], cwd=root, env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )

    assert child.stdin is not None and child.stdout is not None and child.stderr is not None

    def command(op, job_id):
        child.stdin.write(json.dumps({'op': op, 'id': job_id, 'now': clock[0].isoformat()}) + '\n')
        child.stdin.flush()
        with selectors.DefaultSelector() as ready:
            ready.register(child.stdout, selectors.EVENT_READ)
            assert ready.select(timeout=10), 'owner stopped replying'
        line = child.stdout.readline()
        assert line, child.stderr.read() if child.poll() is not None else 'owner stopped replying'
        return json.loads(line)

    try:
        yield child, command
    finally:
        child.stdin.close()
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=10)
        child.stdout.close()
        child.stderr.close()


def _due_recurring(clock):
    job = jobs.create_job(prompt='offline synthetic work', schedule='every 1m')
    jobs.update_job(job['id'], {'next_run_at': clock[0].isoformat()})
    return job['id']


@pytest.mark.platforms('posix')
def test_live_direct_owner_survives_multi_tick_heartbeats(clock, owner_process, caplog):
    child, command = owner_process
    job_id = _due_recurring(clock)
    owned = command('claim', job_id)
    initial = jobs.get_job(job_id)
    assert str(child.pid) in owned['owner']
    # Advance beyond the original lease while refreshing the exact acquisition token.
    for _ in range(4):
        clock[0] += timedelta(seconds=FIRE_CLAIM_TTL_SECONDS / 2)
        assert command('heartbeat', job_id) is True
        due = jobs.get_due_jobs()
        jobs.advance_next_runs([job['id'] for job in due])
        assert due == [], 'a live cross-process fire owner is not new due work'
        stored = jobs.get_job(job_id)
        assert stored['next_run_at'] == initial['next_run_at']
        assert stored.get('pending_slot') is None
        assert stored.get('last_dispatch') == initial.get('last_dispatch')
        assert stored['fire_claim']['by'] == owned['owner']
        assert executions.get_execution(owned['execution_id'])['status'] == 'running'
    assert 'scheduler stopped before dispatch' not in caplog.text
    assert command('finish', job_id) is True
    assert executions.get_execution(owned['execution_id'])['status'] == 'completed'
    assert jobs.get_job(job_id)['fire_claim'] is None
    assert len(executions.list_executions(job_id=job_id)) == 1


@pytest.mark.platforms('posix')
def test_dead_direct_owner_is_due_before_lease_expiry(clock, owner_process):
    child, command = owner_process
    job_id = _due_recurring(clock)
    command('claim', job_id)
    child.terminate()
    child.wait(timeout=10)
    clock[0] += timedelta(seconds=61)
    assert [job['id'] for job in jobs.get_due_jobs()] == [job_id]
    assert jobs.claim_job_for_fire(job_id) is True


@pytest.mark.parametrize('claim', [
    {'at': 'invalid', 'by': 'remote:1:token'},
    {'by': 'remote:1:token'},
    None,
])
def test_malformed_fire_claim_does_not_wedge_due_work(clock, claim):
    job_id = _due_recurring(clock)
    jobs.update_job(job_id, {'fire_claim': claim})
    assert [job['id'] for job in jobs.get_due_jobs()] == [job_id]


def test_expired_and_future_fire_claims_do_not_wedge_due_work(clock):
    for offset in (-FIRE_CLAIM_TTL_SECONDS, 60):
        job_id = _due_recurring(clock)
        jobs.update_job(job_id, {'fire_claim': {
            'at': (clock[0] + timedelta(seconds=offset)).isoformat(), 'by': 'remote:1:token',
        }})
        assert job_id in [job['id'] for job in jobs.get_due_jobs()]
        jobs.pause_job(job_id)


@pytest.mark.parametrize('schedule', ['every 1m', '* * * * *', 'in 1m'])
@pytest.mark.parametrize('missing_next', [False, True])
def test_live_fire_lease_precedes_pending_restore_and_schedule_repair(clock, schedule, missing_next, caplog):
    from cron.occurrences import pending_slot_stamp

    job = jobs.create_job(prompt='synthetic repair candidate', schedule=schedule)
    job_id = job['id']
    assert jobs.claim_job_for_fire(job_id) is True
    slot = (clock[0] - timedelta(seconds=10)).isoformat()
    # Model a retained pre-claim stamp, not an operator schedule edit (update_job clears it).
    with jobs._jobs_lock():
        records = jobs.load_jobs()
        record, = records
        record.update(
            next_run_at=None if missing_next else slot,
            pending_slot=pending_slot_stamp(slot, clock[0]),
        )
        jobs.save_jobs(records)
    before = jobs.get_job(job_id)
    assert before['pending_slot']['scheduled_at'] == slot
    assert jobs.get_due_jobs() == []
    assert jobs.get_job(job_id) == before
    assert 'scheduler stopped before dispatch' not in caplog.text


@pytest.mark.platforms('posix')
def test_expired_lease_recovers_even_when_owner_process_is_alive(clock, owner_process):
    child, command = owner_process
    job_id = _due_recurring(clock)
    owned = command('claim', job_id)
    clock[0] += timedelta(seconds=FIRE_CLAIM_TTL_SECONDS)
    assert child.poll() is None
    assert [job['id'] for job in jobs.get_due_jobs()] == [job_id]
    assert jobs.claim_job_for_fire(job_id) is True
    replacement = jobs.get_job(job_id)['fire_claim']
    assert replacement['by'] != owned['owner']
    assert command('heartbeat', job_id) is False
    assert jobs.get_job(job_id)['fire_claim'] == replacement


@pytest.mark.platforms('posix')
def test_claim_race_with_direct_owner_is_cancelled_not_failed(clock, owner_process, monkeypatch):
    from cron import scheduler

    _, command = owner_process
    job_id = _due_recurring(clock)
    due, = jobs.get_due_jobs()
    jobs.advance_next_runs([job_id])
    due['execution_id'] = executions.create_execution(job_id, source='tick')['id']
    # The direct wake wins AFTER due discovery but BEFORE the queued tick worker starts.
    owned = command('claim', job_id)
    before = jobs.get_job(job_id)
    monkeypatch.setattr(scheduler, 'run_one_job', lambda *_a, **_kw: pytest.fail('busy job ran'))
    assert scheduler._process_due_job(due, None, None, False) is True
    receipt = executions.get_execution(due['execution_id'])
    assert receipt['status'] == 'cancelled', 'a lost admission race is not a failed run'
    assert receipt['started_at'] is None
    assert 'not started' in receipt['error']
    assert executions.get_execution(owned['execution_id'])['status'] == 'running'
    assert jobs.get_job(job_id) == before


def test_fire_claim_storage_failure_still_records_failed_execution(clock, monkeypatch):
    from cron import scheduler

    job_id = _due_recurring(clock)
    due, = jobs.get_due_jobs()
    jobs.advance_next_runs([job_id])
    due['execution_id'] = executions.create_execution(job_id, source='tick')['id']
    before = jobs.get_job(job_id)

    def unwritable(*_args, **_kwargs):
        raise OSError('synthetic read-only cron store')

    monkeypatch.setattr(jobs, 'save_jobs', unwritable)
    monkeypatch.setattr(scheduler, 'run_one_job', lambda *_a, **_kw: pytest.fail('unclaimed job ran'))
    assert scheduler._process_due_job(due, None, None, False) is False
    receipt = executions.get_execution(due['execution_id'])
    assert receipt['status'] == 'failed'
    assert receipt['started_at'] is None
    assert 'Cron store unwritable; not started' in receipt['error']
    assert jobs.get_job(job_id) == before
