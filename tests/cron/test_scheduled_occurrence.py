"""Completed scheduled attempts survive a jobs.json rollback, not just a process restart."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from datetime import UTC
from tests.fixtures.child_env import hermes_child_env


_FIRE = """
import json
import os
from pathlib import Path
import subprocess
import sys
from cron import jobs, scheduler
from cron.scheduler_provider import InProcessCronScheduler
if sys.argv[1] == 'builtin':
    scheduler.tick(verbose=False, sync=True)
else:
    provider = InProcessCronScheduler()
    for job in jobs.load_jobs():
        if sys.argv[1] != 'worker':
            provider.fire_due(job['id'], force=sys.argv[1] == 'manual')
            continue
        from cron.executions import mark_execution_handoff_pending
        claim = provider.claim_fire(job['id'])
        if claim is None:
            continue
        mark_execution_handoff_pending(claim['execution_id'])
        home = Path(os.environ['HERMES_HOME'])
        payload = home / (claim['execution_id'] + '.json')
        ack = home / (claim['execution_id'] + '.ready')
        payload.write_text(json.dumps({'job': claim, 'profile_home': str(home),
                                       'multiplex_active': False}))
        subprocess.run([sys.executable, '-m', 'cron.scheduler',
                        '--external-worker-file', str(payload), '--ack-file', str(ack)],
                       stdin=subprocess.DEVNULL, check=True, timeout=60)
        assert json.loads(ack.read_text())['pid'] != os.getpid()
"""


def _fire(home, mode):
    env = hermes_child_env(lambda k: not k.startswith(('HERMES_', '_HERMES_')) and not k.endswith(('_API_KEY', '_TOKEN')))
    env['HERMES_HOME'] = str(home)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[2])
    result = subprocess.run([sys.executable, '-c', _FIRE, mode], env=env,
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=90, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('mode', ['builtin', 'provider', 'worker'])
def test_completed_occurrence_survives_restart_and_prestamp_rollback(tmp_path, mode):
    from datetime import timedelta
    from hermes_time import now

    home = tmp_path / mode
    cron = home / 'cron'
    cron.mkdir(parents=True)
    effect = home / 'effects.txt'
    (home / 'scripts').mkdir()
    script = home / 'scripts' / 'effect.py'
    script.write_text(f"from pathlib import Path\np = Path({str(effect)!r})\n"
                      "with p.open('a') as f: f.write('effect\\n')\nprint('done')\n")
    slot = (now() - timedelta(minutes=30)).isoformat()
    job = {'id': 'occurrence', 'name': 'occurrence', 'prompt': '',
           'schedule': {'kind': 'interval', 'minutes': 240},
           'next_run_at': slot, 'enabled': True, 'state': 'scheduled',
           'script': str(script), 'no_agent': True, 'deliver': 'local',
           'repeat': {'times': None, 'completed': 0}}
    snapshot = json.dumps({'jobs': [job]})
    store = cron / 'jobs.json'
    store.write_text(snapshot)
    _fire(home, mode)
    assert effect.read_text().splitlines() == ['effect']
    store.write_text(snapshot)  # no last_dispatch stamp, no post-completion fields
    _fire(home, mode)  # a fresh interpreter, same authoritative ledger
    assert effect.read_text().splitlines() == ['effect'], 'completed occurrence executed twice'

    # A different missed slot must remain runnable despite the completed row.
    job['next_run_at'] = (now() - timedelta(minutes=10)).isoformat()
    store.write_text(json.dumps({'jobs': [job]}))
    _fire(home, mode)
    assert len(effect.read_text().splitlines()) == 2
    # Manual force is not a completion of the pending scheduled slot.
    job['next_run_at'] = (now() - timedelta(minutes=5)).isoformat()
    pending = json.dumps({'jobs': [job]})
    store.write_text(pending)
    _fire(home, 'manual')
    store.write_text(pending)
    _fire(home, mode)
    assert len(effect.read_text().splitlines()) == 4


@pytest.mark.parametrize("successor_first", [True, False])
@pytest.mark.parametrize("scan_save_fails", [False, True])
def test_queued_tick_cannot_replay_a_recovered_slot(tmp_path, monkeypatch, successor_first, scan_save_fails):
    """A worker can sit behind another job in the pool longer than the pending-slot lease."""
    from datetime import timedelta
    from unittest.mock import patch

    from cron import executions, jobs, scheduler
    from cron.constants import FIRE_CLAIM_TTL_SECONDS
    from hermes_time import now

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "executions.db")
    effects = tmp_path / "effects.txt"
    script = tmp_path / "scripts" / "fire.py"
    script.parent.mkdir()
    script.write_text(f"with open({str(effects)!r}, 'a') as f: f.write('ran\\n')\nprint('done')\n")
    job_id = jobs.create_job(prompt=None, schedule="every 1h", script=str(script),
                             no_agent=True, deliver="local")["id"]
    clock = now() - timedelta(seconds=FIRE_CLAIM_TTL_SECONDS + 1)
    jobs.update_job(job_id, {"next_run_at": clock.isoformat()})
    monkeypatch.setattr(jobs, "_hermes_now", lambda: clock)

    def queue(owner):
        monkeypatch.setenv("HERMES_MACHINE_ID", owner)
        if owner == "second" and scan_save_fails:
            # The scan returns due work even if saving its repairs fails. The next write succeeds.
            with patch.object(jobs, "save_jobs", side_effect=OSError("disk full")):
                [job] = jobs.get_due_jobs()
        else:
            [job] = jobs.get_due_jobs()
        jobs.advance_next_run(job_id)
        receipt = executions.create_execution(job_id, source="builtin", scheduled_instant=job["_scheduled_instant"])
        return dict(job, execution_id=receipt["id"])

    original = queue("first")
    clock += timedelta(seconds=FIRE_CLAIM_TTL_SECONDS + 1)
    successor = queue("second")
    assert original["_scheduled_instant"] == successor["_scheduled_instant"]
    # A persisted takeover invalidates the old worker. If the save failed, both
    # workers see the same old stamp and only the first one to claim should run.
    winner = original if scan_save_fails and not successor_first else successor
    workers = [("first", original), ("second", successor)]
    for owner, queued in reversed(workers) if successor_first else workers:
        monkeypatch.setenv("HERMES_MACHINE_ID", owner)
        before = jobs.get_job(job_id)
        scheduler._process_due_job(queued, None, None, False)
        status = executions.get_execution(queued["execution_id"])["status"]
        if queued is winner:
            assert status == "completed"
        else:
            assert status == "failed"
            assert jobs.get_job(job_id) == before

    assert effects.read_text().splitlines() == ["ran"]
    assert jobs.get_job(job_id)["repeat"]["completed"] == 1


def test_queued_recurring_worker_cannot_spend_a_replacement_reminder(tmp_path, monkeypatch):
    """A recurring dispatch can be waiting in the pool when its schedule becomes a one-shot."""
    from datetime import timedelta

    from cron import executions, jobs, scheduler
    from hermes_time import now

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "executions.db")
    clock = now()
    monkeypatch.setattr(jobs, "_hermes_now", lambda: clock)
    job_id = jobs.create_job(prompt="digest", schedule="every 1h")["id"]
    jobs.update_job(job_id, {"next_run_at": clock.isoformat()})
    [queued] = jobs.get_due_jobs()
    jobs.advance_next_run(job_id)
    receipt = executions.create_execution(job_id, source="builtin", scheduled_instant=queued["_scheduled_instant"])
    jobs.update_job(job_id, {"schedule": "in 3h"})
    reminder = jobs.get_job(job_id)
    ran = []
    monkeypatch.setattr(scheduler, "run_one_job", lambda job, **kwargs: ran.append(job["id"]))
    scheduler._process_due_job(dict(queued, execution_id=receipt["id"]), None, None, False)
    assert ran == []
    assert executions.get_execution(receipt["id"])["status"] == "failed"
    assert jobs.get_job(job_id) == reminder
    clock += timedelta(hours=3, seconds=1)
    [due] = jobs.get_due_jobs()
    assert due["id"] == job_id


@pytest.mark.parametrize("same_process", [True, False])
def test_short_interval_does_not_replace_a_queued_slot(tmp_path, monkeypatch, same_process):
    from datetime import timedelta

    from cron import jobs, scheduler
    from hermes_time import now

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_MACHINE_ID", "first")
    clock = now()
    monkeypatch.setattr(jobs, "_hermes_now", lambda: clock)
    job_id = jobs.create_job(prompt="digest", schedule="every 1m")["id"]
    jobs.update_job(job_id, {"next_run_at": clock.isoformat()})
    [queued] = jobs.get_due_jobs()
    jobs.advance_next_run(job_id)
    stamp = jobs.get_job(job_id)["pending_slot"]
    assert stamp["scheduled_at"] == queued["next_run_at"]
    if same_process:
        assert scheduler.try_register_running_job(job_id)
    else:
        monkeypatch.setenv("HERMES_MACHINE_ID", "second")
    try:
        clock += timedelta(seconds=61)
        assert not jobs.get_due_jobs()
        assert jobs.get_job(job_id)["pending_slot"] == stamp
    finally:
        if same_process:
            scheduler.release_running_job(job_id)


@pytest.mark.parametrize("mode", ["manual", "force", "trigger"])
def test_run_now_takes_over_an_already_due_queued_slot(tmp_path, monkeypatch, mode):
    """The pre-dispatch advance must not turn a run-now after the due time into an extra fire."""
    from cron import jobs
    from hermes_time import now

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    clock = now()
    monkeypatch.setattr(jobs, "_hermes_now", lambda: clock)
    job_id = jobs.create_job(prompt="digest", schedule="every 1h", repeat=2)["id"]
    jobs.update_job(job_id, {"next_run_at": clock.isoformat()})
    [queued] = jobs.get_due_jobs()
    jobs.advance_next_run(job_id)
    next_slot = jobs.get_job(job_id)["next_run_at"]
    if mode == "trigger":
        jobs.trigger_job(job_id)
    assert jobs.claim_job_for_fire(job_id, manual=mode == "manual", force=mode == "force")
    assert jobs.mark_job_run(job_id, True)
    after = jobs.get_job(job_id)
    assert after["repeat"]["completed"] == 1
    assert after["next_run_at"] == next_slot
    assert not jobs.claim_job_for_fire(job_id, expected_pending_slot=queued["_expected_pending_slot"])


@pytest.mark.parametrize("already_queued", [False, True])
def test_stale_inflight_sweep_preserves_queued_occurrence(tmp_path, monkeypatch, already_queued):
    """The sweep runs after the scan. A stale local registration isn't a completed run."""
    import time

    from cron import jobs, scheduler
    from hermes_time import now

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    job_id = jobs.create_job(prompt="digest", schedule="every 1h")["id"]
    jobs.update_job(job_id, {"next_run_at": now().isoformat()})
    if already_queued:
        [queued] = jobs.get_due_jobs()
        jobs.advance_next_run(job_id)

    assert scheduler.try_register_running_job(job_id, future=None)
    try:
        scheduler._running_since[scheduler._inflight_key(job_id)] = time.time() - 6 * 3600
        due = jobs.get_due_jobs()
        if already_queued:
            assert not due  # still registered locally, so the sweep reloads the store
        else:
            [queued] = due
        before = jobs.get_job(job_id)
        scheduler._sweep_stale_inflight_for_tick(due)
        after = jobs.get_job(job_id)
        assert job_id not in scheduler.get_running_job_ids()
        assert after["pending_slot"] == before["pending_slot"]
        assert after["repeat"]["completed"] == 0
        assert "in-flight" in after["last_failure"]["detail"]
        if already_queued:
            [recovered] = jobs.get_due_jobs()
            assert recovered["_scheduled_instant"] == queued["_scheduled_instant"]
    finally:
        scheduler.release_running_job(job_id)


def test_ledger_migration_and_completion_identity(tmp_path, monkeypatch):
    import sqlite3
    from cron import executions, jobs
    from cron.occurrences import completed_occurrence
    from cron.scheduler_provider import InProcessCronScheduler

    db = tmp_path / 'executions.db'
    monkeypatch.setattr(executions, 'EXECUTIONS_FILE', db)
    # Pre-migration schema, not initialized by the implementation under test.
    with sqlite3.connect(db) as conn:
        conn.execute('''CREATE TABLE executions (
            id TEXT PRIMARY KEY, job_id TEXT NOT NULL, source TEXT NOT NULL,
            process_id TEXT NOT NULL, pid INTEGER NOT NULL, process_started_at INTEGER,
            status TEXT NOT NULL, claimed_at TEXT NOT NULL,
            started_at TEXT, finished_at TEXT, error TEXT)''')
        conn.execute("INSERT INTO executions VALUES "
                     "('legacy','job','builtin','old',-1,NULL,'completed',"
                     "'2026-01-01T00:00:00Z',NULL,NULL,NULL)")
    slot = '2026-01-01T00:00:00+00:00'
    job = {'id': 'job'}
    assert not completed_occurrence(job, slot)
    with sqlite3.connect(db) as conn:
        assert conn.execute('SELECT id, scheduled_instant FROM executions').fetchall() == [('legacy', None)]
    for status in ('failed', 'unknown', 'running', 'claimed'):
        row = executions.create_execution('job', source='control', scheduled_instant=slot)
        with sqlite3.connect(db) as conn:
            conn.execute('UPDATE executions SET status=? WHERE id=?', (status, row['id']))
        assert not completed_occurrence(job, slot)
    row = executions.create_execution('job', source='builtin', scheduled_instant=slot)
    executions.finish_execution(row['id'], success=True)
    executions.create_execution('job', source='manual')  # latest row is not the completed one
    assert completed_occurrence(job, '2026-01-01T08:00:00+0800')
    assert not completed_occurrence(job, '2026-01-01T00:00:01Z')
    assert not completed_occurrence({'id': 'other'}, slot)

    # Provider capture is before next_run_at advances; adoption cannot lose identity.
    with jobs.use_cron_store(tmp_path / 'cron'):
        stored = jobs.create_job(prompt='test', schedule='every 4h')
        rows = jobs.load_jobs()
        rows[0]['next_run_at'] = slot
        jobs.save_jobs(rows)
        claim = InProcessCronScheduler().claim_fire(stored['id'])
        assert claim is not None
        assert claim['_scheduled_instant'] == slot
        assert claim['next_run_at'] != slot
        assert '_scheduled_instant' not in jobs.load_jobs()[0]
        executions.mark_execution_handoff_pending(claim['execution_id'])
        adopted = executions.adopt_claimed_execution(claim['execution_id'])
        assert adopted is not None
        assert adopted['scheduled_instant'] == slot

        # A runnable legacy wall-clock value cannot establish an exact UTC identity.
        from datetime import timedelta
        from hermes_time import now
        naive = jobs.create_job(prompt='legacy', schedule='every 4h')
        rows = jobs.load_jobs()
        for item in rows:
            if item['id'] == naive['id']:
                item['next_run_at'] = (now() - timedelta(minutes=10)).replace(tzinfo=None).isoformat()
        jobs.save_jobs(rows)
        due = next(item for item in jobs.get_due_jobs() if item['id'] == naive['id'])
        assert due['_scheduled_instant'] is None


def test_completion_before_occurrence_does_not_prove_slot_completed(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from cron import executions
    from cron.occurrences import completed_occurrence

    monkeypatch.setattr(executions, 'EXECUTIONS_FILE', tmp_path / 'executions.db')
    slot = '2026-01-05T00:00:00+00:00'
    monkeypatch.setattr(executions, '_hermes_now', lambda: datetime(2026, 1, 1, tzinfo=UTC))
    poisoned = executions.create_execution('job', source='control', scheduled_instant=slot)
    executions.finish_execution(poisoned['id'], success=True)

    assert not completed_occurrence({'id': 'job'}, slot)

    monkeypatch.setattr(executions, '_hermes_now', lambda: datetime(2026, 1, 5, tzinfo=UTC))
    legitimate = executions.create_execution('job', source='builtin', scheduled_instant=slot)
    executions.finish_execution(legitimate['id'], success=True)

    assert completed_occurrence({'id': 'job'}, slot)


def test_completed_occurrence_skip_names_job_slot_and_row(tmp_path, monkeypatch, caplog):
    """A due slot the dedup gate consumes (already completed, e.g. after a jobs.json rollback)
    leaves no run and no ledger row, so the skip itself must be logged with the job, the
    instant and the completed execution (#111414: a consumed slot left zero trace)."""
    import logging
    from datetime import timedelta

    from cron import executions, jobs
    from hermes_time import now

    monkeypatch.setattr(executions, 'EXECUTIONS_FILE', tmp_path / 'executions.db')
    slot = (now() - timedelta(minutes=2)).isoformat()
    with jobs.use_cron_store(tmp_path / 'cron'):
        stored = jobs.create_job(prompt='test', schedule='every 4h')
        rows = jobs.load_jobs()
        rows[0]['next_run_at'] = slot
        jobs.save_jobs(rows)
        completed = executions.create_execution(stored['id'], source='builtin', scheduled_instant=slot)
        executions.finish_execution(completed['id'], success=True)

        with caplog.at_level(logging.WARNING, logger='cron.occurrences'):
            assert jobs.get_due_jobs() == []

        assert jobs.load_jobs()[0]['next_run_at'] != slot
    skip = [r.getMessage() for r in caplog.records if completed['id'] in r.getMessage()]
    assert len(skip) == 1, caplog.text
    assert stored['id'] in skip[0]
    from cron.occurrences import scheduled_instant
    assert scheduled_instant(slot) in skip[0]
