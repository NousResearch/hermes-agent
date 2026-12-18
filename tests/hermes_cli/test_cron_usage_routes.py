"""Routine cost routes: per-job spend (``/api/cron/usage``), per-run usage on run history, and the
schedule's check forecast (``/api/cron/forecast``).

Runs are admitted through the real unified-runtime producer (``gateway/session_cron.py``) over
SQLite and the real execution ledger, then read through the real route functions in a temp default
profile, the way the Desktop's Routines and Usage pages read them.
"""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi import HTTPException

import hermes_cli.web_routers.cron as cron_routes
import hermes_time
from cron import executions, jobs
from gateway import session_cron
from persistence_assembly import close_stores_under
from tests.fakes.cron_owner import cron_owner
from tests.fixtures.storage_seed import seed_messages, seed_usage, settle_claim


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


async def _fire(authority, job_id, *, instant=None, success=True, **usage):
    """One finished attempt: its ledger row (bound to ``instant`` when it is a scheduled
    occurrence), the owner's run session with one priced or unpriced model call, then the end."""
    execution_id = executions.create_execution(job_id, source='test', scheduled_instant=instant)['id']
    executions.mark_execution_running(execution_id)
    receipt = await session_cron.operation(
        authority, 'submit', {'job_id': job_id, 'request_id': execution_id, 'extra_prompt': None})
    session_id = receipt['session_id']
    store = authority.persistence
    seed_messages(store, session_id, {'role': 'user', 'content': f'run {job_id}'})
    claim = store.admissions.claim(epoch=authority.epoch, session_id=session_id)
    seed_usage(store, session_id, api_call_count=1, **usage)
    settle_claim(store, claim, result={'result': {'cron_result': [success, 'doc', 'done', None]}, 'usage': {}})
    store.sessions.end(session_id, 'cron_complete' if success else 'cron_failed')
    executions.finish_execution(execution_id, success=success, error=None if success else 'boom')
    return session_id


@pytest.mark.asyncio
async def test_a_running_retry_is_labelled_before_it_finishes(owner):
    job = jobs.create_job(prompt='check inbox', name='Inbox check', schedule='every 5m')['id']
    slot = '2026-12-14T10:00:00+00:00'
    await _fire(owner, job, instant=slot, success=False)
    retry = executions.create_execution(job, source='test', scheduled_instant=slot)['id']
    executions.mark_execution_running(retry)
    receipt = await session_cron.operation(
        owner, 'submit', {'job_id': job, 'request_id': retry, 'extra_prompt': None})

    runs = cron_routes._list_cron_job_runs_sync(job, profile='default', limit=20)['runs']
    live = next(run for run in runs if run['id'] == receipt['session_id'])
    assert live['retry_attempt'] == 2


def _by_id(rows):
    return {row['job_id']: row for row in rows}


@pytest.mark.asyncio
async def test_each_routine_is_ranked_on_its_own_spend(owner):
    # Two routines share a name but run different models; a third is a script that never calls a model.
    big = jobs.create_job(prompt='check inbox', name='Inbox check', schedule='every 5m', model='m-big')['id']
    small = jobs.create_job(prompt='check inbox', name='Inbox check', schedule='every 5m', model='m-small')['id']
    quiet = jobs.create_job(prompt='watch', name='Watcher', schedule='every 5m')['id']
    slot = '2026-12-14T10:00:00+00:00'
    await _fire(owner, big, instant=slot, success=False, model='m-big', billing_provider='p',
                input_tokens=900, output_tokens=100, estimated_cost_usd=0.5)
    retry = await _fire(owner, big, instant=slot, model='m-big', billing_provider='p',
                        input_tokens=90, output_tokens=10, estimated_cost_usd=0.1)
    await _fire(owner, small, model='m-small', billing_provider='p', input_tokens=30, output_tokens=5)
    silent = executions.create_execution(quiet, source='test')['id']
    executions.mark_execution_running(silent)
    # A check still running, or one that failed with no usage behind it, is not yet a check that made
    # no model call: only a completed one is.
    pending = _by_id(cron_routes._cron_usage_sync('default', 30)['jobs'])[quiet]
    assert (pending['checks'], pending['silent_checks']) == (1, 0)
    executions.finish_execution(silent, success=True)
    broken = executions.create_execution(small, source='test')['id']
    executions.finish_execution(broken, success=False, error='boom')

    rows = _by_id(cron_routes._cron_usage_sync('default', 30)['jobs'])
    assert rows[small]['silent_checks'] == 0

    # The failed attempt still cost money and counts once; its retry counts once more, flagged as a retry.
    assert (rows[big]['checks'], rows[big]['model_runs'], rows[big]['retries'], rows[big]['failed']) == (2, 2, 1, 1)
    assert rows[big]['cost_usd'] == pytest.approx(0.6)
    assert rows[big]['tokens'] == 1100 and rows[big]['models'] == ['m-big']
    # The same-named routine on another model is its own row; its unpriced spend stays unknown.
    assert rows[small]['name'] == rows[big]['name'] == 'Inbox check'
    assert (rows[small]['cost_usd'], rows[small]['unknown_cost_runs'], rows[small]['models']) == (None, 1, ['m-small'])
    # A check that called no model adds a silent check and no charge.
    assert (rows[quiet]['checks'], rows[quiet]['silent_checks'], rows[quiet]['tokens'], rows[quiet]['cost_usd']) == (1, 1, 0, None)

    runs = cron_routes._list_cron_job_runs_sync(big, profile='default', limit=20)['runs']
    retried = next(run for run in runs if run['id'] == retry)
    assert retried['retry_attempt'] == 2
    assert retried['run_usage']['cost_usd'] == pytest.approx(0.1)
    assert all('run_usage' not in run for run in cron_routes._list_cron_job_runs_sync(quiet, profile='default')['runs'])
    # Delivering a run's output, even twice over (a replayed enqueue, a late outcome), is not another check or charge.
    from cron import delivery_queue
    delivered = executions.latest_execution(big)['id']
    for _ in range(2):
        delivery_queue.enqueue(delivered, jobs.get_job(big), 'inbox summary')
        executions.settle_delivery_outcome(delivered, 'delivered')
    assert _by_id(cron_routes._cron_usage_sync('default', 30)['jobs'])[big] == rows[big]
    with pytest.raises(HTTPException):
        cron_routes._cron_usage_sync('default', 12)


def test_forecast_counts_a_days_checks_capped_by_the_runs_left(owner):
    now = datetime(2026, 12, 14, 9, 0, tzinfo=ZoneInfo('UTC'))
    from cron.usage import forecast_checks

    every_five = forecast_checks('every 5m', now=now)
    assert (every_five['checks'], every_five['limited'], every_five['remaining']) == (288, False, None)
    assert forecast_checks('*/5 * * * *', now=now)['checks'] == 288
    capped = forecast_checks('every 5m', repeat=10, completed=4, now=now)
    assert (capped['checks'], capped['scheduled'], capped['limited'], capped['remaining']) == (6, 288, True, 6)
    once = forecast_checks((now + timedelta(hours=2)).isoformat(), now=now)
    assert (once['kind'], once['checks']) == ('once', 1)
    assert forecast_checks('0 9 * * 1', now=now)['checks'] == 0
    assert cron_routes._cron_forecast_sync('every 5m', None, 0, None, 'default')['checks'] in (288, 289)
    with pytest.raises(HTTPException) as refused:
        cron_routes._cron_forecast_sync('whenever you like', None, 0, None, 'default')
    assert refused.value.status_code == 400


def test_forecast_reads_a_saved_routine_the_way_the_scheduler_and_save_path_do(owner):
    from cron.usage import forecast_checks

    # A day is 24 elapsed hours even across a daylight-saving change in the profile's zone.
    eve = datetime(2026, 3, 7, 12, 0, tzinfo=ZoneInfo('America/New_York'))
    assert forecast_checks('every 5m', now=eve)['checks'] == 288
    # A saved interval keeps its position: due in an hour, every 2 days, it checks once today.
    now = datetime.now(ZoneInfo('UTC'))
    soon = (now + timedelta(hours=1)).isoformat()
    assert forecast_checks('every 2d', now=now)['checks'] == 0
    assert forecast_checks('every 2d', now=now, next_run_at=soon)['checks'] == 1
    every_2d = jobs.create_job(prompt='p', name='slow', schedule='every 2d')
    jobs.update_job(every_2d['id'], {'next_run_at': soon})
    assert cron_routes._cron_forecast_sync('every 2d', None, 0, None, 'default', every_2d['id'])['checks'] == 1
    # An unrun one-shot moved to a recurring schedule saves with no run limit, so it previews none.
    once = jobs.create_job(prompt='p', name='once', schedule=(now + timedelta(hours=2)).isoformat())
    assert once['repeat']['times'] == 1
    moved = cron_routes._cron_forecast_sync('every 5m', None, 0, None, 'default', once['id'])
    assert (moved['remaining'], moved['checks']) == (None, moved['scheduled'])
    # An explicit limit still caps it; ``repeat <= 0`` is an explicit "no limit".
    assert cron_routes._cron_forecast_sync('every 5m', 3, 0, None, 'default', once['id'])['checks'] == 3
    assert cron_routes._cron_forecast_sync('every 5m', 0, 0, None, 'default', once['id'])['remaining'] is None


def test_forecast_reads_a_saved_fire_the_way_the_due_scan_does(owner):
    now = datetime.now(ZoneInfo('UTC'))
    job_id = jobs.create_job(prompt='p', name='slow', schedule='every 2d')['id']

    def checks(next_run_at, **fields):
        jobs.update_job(job_id, {'next_run_at': next_run_at, **fields})
        return cron_routes._cron_forecast_sync('every 2d', None, 0, None, 'default', job_id)['checks']

    # A legacy naive stamp reads as the scheduler reads it (no naive-vs-aware TypeError).
    assert checks((now + timedelta(hours=1)).replace(tzinfo=None).isoformat()) == 1
    # A fire the ticker has not reached yet still runs at the next tick.
    assert checks((now - timedelta(seconds=30)).isoformat()) == 1
    # Past its grace it runs once only when the job catches up; otherwise the scheduler skips it.
    assert checks((now - timedelta(hours=3)).isoformat(), catch_up=True) == 1
    assert checks((now - timedelta(hours=3)).isoformat(), catch_up=False) == 0


@pytest.mark.parametrize(('schedule', 'stored', 'at', 'catch_up'), [
    ('every 2h', '2026-03-08T06:30:00+00:00', '2026-03-08T07:10:00+00:00', False),  # spring forward
    ('every 2h', '2026-11-01T04:50:00+00:00', '2026-11-01T06:10:00+00:00', False),  # fall back
    ('every 30m', '2026-11-01T05:20:00+00:00', '2026-11-01T06:10:00+00:00', True),  # repeated hour
    (None, '2026-06-01T13:00:00+00:00', '2026-06-01T13:00:30+00:00', None),  # one-shot in its grace
    (None, '2026-06-01T13:00:00+00:00', '2026-06-01T13:10:00+00:00', True),  # one-shot catching up
    (None, '2026-06-01T13:00:00+00:00', '2026-06-01T13:10:00+00:00', None),  # one-shot missed
])
def test_forecast_counts_a_check_now_exactly_when_the_due_scan_runs_it(owner, monkeypatch, schedule, stored, at,
                                                                        catch_up):
    # New York wall clocks: lateness is elapsed time, so a daylight-saving hour neither hides nor
    # invents a due fire.
    ny = ZoneInfo('America/New_York')
    clock = {'now': datetime(2026, 1, 1, tzinfo=ny)}
    monkeypatch.setattr(hermes_time, 'get_timezone', lambda: ny)
    monkeypatch.setattr(cron_routes, '_get_timezone', lambda: ny)
    monkeypatch.setattr(hermes_time, 'now', lambda: clock['now'])
    monkeypatch.setattr(jobs, '_hermes_now', lambda: clock['now'])
    schedule = schedule or datetime.fromisoformat(stored).astimezone(ny).isoformat()
    job_id = jobs.create_job(prompt='p', name='dst', schedule=schedule)['id']
    fields = {'next_run_at': datetime.fromisoformat(stored).astimezone(ny).isoformat()}
    if catch_up is not None:
        fields['catch_up'] = catch_up
    jobs.update_job(job_id, fields)
    clock['now'] = datetime.fromisoformat(at).astimezone(ny)
    first = cron_routes._cron_forecast_sync(schedule, None, 0, None, 'default', job_id)['first_at']
    runs = any(job['id'] == job_id for job in jobs.get_due_jobs())
    # Timestamps: PEP 495 makes an inter-zone ``==`` false inside the repeated hour.
    first_ts, now_ts = first and datetime.fromisoformat(first).timestamp(), clock['now'].timestamp()
    assert (first_ts == now_ts) == runs
    assert first_ts is None or first_ts >= now_ts


def test_saving_an_unchanged_interval_keeps_the_fire_its_forecast_showed(owner):
    from hermes_cli.web_models import CronJobUpdate

    now = datetime.now(ZoneInfo('UTC'))
    soon = (now + timedelta(hours=1)).isoformat()
    job_id = jobs.create_job(prompt='p', name='slow', schedule='every 2d')['id']
    jobs.update_job(job_id, {'next_run_at': soon})
    forecast = cron_routes._cron_forecast_sync('every 2d', None, 0, None, 'default', job_id)
    assert forecast['checks'] == 1
    # The editor sends the untouched schedule back with a rename; the save keeps the forecast's fire.
    saved = cron_routes._update_cron_job_sync(
        job_id, CronJobUpdate(updates={'name': 'slower', 'schedule': 'every 2d', 'deliver': 'local'}), 'default')
    assert (saved['name'], saved['next_run_at']) == ('slower', soon)
    # A real schedule change still moves the fire, as its forecast (no saved fire) says.
    changed = cron_routes._update_cron_job_sync(job_id, CronJobUpdate(updates={'schedule': 'every 3d'}), 'default')
    assert changed['next_run_at'] != soon


def test_skipped_slots_are_not_checks_and_any_terminal_row_can_mark_history_limited(owner, monkeypatch):
    job_id = jobs.create_job(prompt='p', name='skips', schedule='every 5m')['id']
    executions.record_missed_occurrences(job_id, count=3, first_instant='2026-12-14T10:00:00+00:00', detail='offline')
    row = _by_id(cron_routes._cron_usage_sync('default', 30)['jobs'])[job_id]
    assert (row['checks'], row['retries'], row['history_limited']) == (0, 0, False)
    # Retention counts cancelled and missed rows toward the cap, so reaching it on them warns too.
    monkeypatch.setattr(executions, 'MAX_TERMINAL_EXECUTIONS', 1)
    assert _by_id(cron_routes._cron_usage_sync('default', 30)['jobs'])[job_id]['history_limited'] is True
