"""Gateway-owned tick -> admission -> FIFO -> run_job, with real scripts and a real agent.

Only the provider is a loopback fake. Suppressed fires retain ENDED resumable receipts and
terminal admissions, not open rows; no_agent bypasses admission. Exact retries and owner
restart must not repeat gates, inference or the firing scheduler's bookkeeping tail.
"""
import asyncio
from datetime import timedelta
import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.fixtures.storage_holder import policy_key, raw_holder
from persistence_assembly import open_persistence, profile_scope
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
from tests.waiting import async_wait_until


def _counts(home, db):
    with raw_holder(db)._read_ctx() as conn:
        counts = {
            'sessions': conn.execute("SELECT COUNT(*) FROM sessions WHERE source='cron'").fetchone()[0],
            'open_sessions': conn.execute("SELECT COUNT(*) FROM sessions WHERE source='cron' AND ended_at IS NULL").fetchone()[0],
            'receipts': conn.execute('SELECT COUNT(*) FROM state_meta WHERE key GLOB ?', (policy_key() + '*',)).fetchone()[0],
            'admissions': conn.execute('SELECT COUNT(*) FROM session_admissions').fetchone()[0],
            'routing': conn.execute('SELECT COUNT(*) FROM gateway_routing').fetchone()[0],
        }
    mirror = home / 'sessions' / 'sessions.json'
    data = json.loads(mirror.read_text()) if mirror.exists() else {}
    counts['sessions_json'] = sum(1 for key in data if not key.startswith('_'))
    counts['journals'] = len(list((home / 'cron' / 'admissions').glob('*.json')))
    return counts


_NOTHING = dict(sessions=0, open_sessions=0, receipts=0, admissions=0, routing=0,
                sessions_json=0, journals=0)
_ENDED = dict(_NOTHING, sessions=1, receipts=1, admissions=1, routing=1)


@pytest.fixture
def owner(tmp_path, monkeypatch):
    from cron import jobs
    import cron.scheduler as sched
    from cron import executions
    from hermes_cli import runtime_provider

    home = tmp_path / 'home'
    for sub in ('cron', 'scripts', 'sessions'):
        (home / sub).mkdir(parents=True)
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.delenv('INVOCATION_ID', raising=False)
    monkeypatch.setattr(executions, 'EXECUTIONS_FILE', home / 'cron' / 'executions.db')
    monkeypatch.setattr(sched, '_hermes_home', home)
    monkeypatch.setattr(sched, '_sweep_mcp_orphans', lambda: None)
    monkeypatch.setattr(sched, '_resolve_cron_enabled_toolsets', lambda *a: [])
    sched._running_job_ids.clear()
    effects = {}
    for name in ('save_job_output', 'mark_job_run', '_deliver_result'):
        spy = Mock(wraps=getattr(sched, name))
        monkeypatch.setattr(sched, name, spy)
        effects[name] = spy
    with FakeLLMServer(lambda _: Text('agent done'), aux=lambda _: Text('agent done')) as server:
        write_hermes_home(home, server.base_url, extra_config='cron:\n  preflight: false\n')
        monkeypatch.setattr(runtime_provider, 'resolve_runtime_provider', lambda **kw: {
            'provider': 'custom', 'api_key': 'sk-fake-e2e', 'base_url': server.base_url,
            'api_mode': 'chat_completions'})
        with jobs.use_cron_store(home):
            yield SimpleNamespace(home=home, server=server, effects=effects)
    sched._shutdown_parallel_pool()


def _make_due(job_id):
    from cron import jobs
    stored = jobs.load_jobs()
    # Preserve subsecond precision: truncation aliases two fast test fires to the same occurrence.
    slot = (jobs._hermes_now() - timedelta(minutes=1)).isoformat()
    next(row for row in stored if row['id'] == job_id)['next_run_at'] = slot
    jobs.save_jobs(stored)


def _script(home, name, output):
    (home / 'scripts' / name).write_text(
        'from pathlib import Path\n'
        'p = Path(__file__).with_suffix(".count")\n'
        'p.write_text(str(int(p.read_text()) + 1) if p.exists() else "1")\n'
        + output + '\n', encoding='utf-8')
    return name


def _jobs(home):
    from cron import jobs
    (home / 'monitor-value').write_text('steady')
    _script(home, 'monitor.py', 'print((Path(__file__).parent.parent / "monitor-value").read_text())')
    _script(home, 'gate.py', 'print(\'{"wakeAgent": false}\')')
    _script(home, 'wake.py', 'print(\'{"wakeAgent": true, "data": "report"}\')')
    _script(home, 'report.py', 'print("no-agent report")')
    common = dict(schedule='every 1h', deliver='local', model='fake-model')
    return {
        'monitor': jobs.create_job(prompt='summarise the change', name='monitor', monitor_script='monitor.py', **common),
        'gate': jobs.create_job(prompt='only when woken', name='gate', script='gate.py', **common),
        'wake': jobs.create_job(prompt='report when woken', name='wake', script='wake.py', **common),
        'real': jobs.create_job(prompt='write the report', name='real', **common),
        'no_agent': jobs.create_job(prompt=None, name='plain script', script='report.py', no_agent=True, **common),
    }


async def _serve(home):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority

    runner = GatewayRunner(GatewayConfig(sessions_dir=home / 'sessions'))
    db = open_persistence(profile_scope(home=home), eager=True)
    runner.session_store._db = db
    runner._session_db = db.aio
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='gated-fire', persistence=db)
    return runner, authority, db


def _stop(authority, db):
    from gateway.session_cron import unbind_owner
    unbind_owner(authority)
    db.close()


async def _settled(authority):
    await async_wait_until(lambda: not any(
        live.task is not None and not live.task.done() for live in authority.sessions.values()), timeout=5)


def _effects(owner):
    return {name: spy.call_count for name, spy in owner.effects.items()}


def _admissions(db):
    with raw_holder(db)._read_ctx() as conn:
        return [dict(row) for row in conn.execute('SELECT * FROM session_admissions')]


async def _fire(owner, authority, db, job, *, script=None, agent=False, suppressed=False, fallback=False):
    # #140222 ruling: a suppressed fire is gated before admission and creates nothing; only an owner
    # without that gate (``fallback``) still admits it and ends the row.
    admitted = not job.get('no_agent') and (not suppressed or fallback)
    from cron import jobs, scheduler
    before = _counts(owner.home, db)
    prior = {r['admission_id'] for r in _admissions(db)}
    requests = len(owner.server.requests)
    effects = _effects(owner)
    deliveries = effects['_deliver_result']
    counter = owner.home / 'scripts' / f'{script}.count' if script else None
    count = int(counter.read_text()) if counter and counter.exists() else 0
    _make_due(job['id'])
    assert await asyncio.to_thread(scheduler.tick, verbose=False) == 1
    await _settled(authority)
    after = _counts(owner.home, db)
    delta = {key: after[key] - before[key] for key in after}
    assert delta == (_ENDED if admitted else _NOTHING), delta
    assert jobs.get_job(job['id'])['last_status'] == 'ok'
    for name in ('save_job_output', 'mark_job_run'):
        assert owner.effects[name].call_count == effects[name] + 1
    if counter:
        assert int(counter.read_text()) == count + 1, 'gate/source executed more than once'
    if agent:
        assert len(owner.server.requests) > requests
    else:
        assert len(owner.server.requests) == requests
    if suppressed:
        assert owner.effects['_deliver_result'].call_count == deliveries
    new = [r for r in _admissions(db) if r['admission_id'] not in prior]
    assert len(new) == (1 if admitted else 0)
    if not new:
        return None
    row = new[0]
    assert row['status'] == 'terminal'
    session = db.sessions.get(row['target_session_id'])
    assert session.ended_at is not None
    messages = [r.as_wire_row() for r in db.messages.read_transcript(row['target_session_id'])]
    if suppressed:
        assert session.end_reason == 'cron_suppressed'
        assert messages == []
    else:
        assert any(m['role'] == 'assistant' and m['content'] == 'agent done' for m in messages)
    print('CRON_LIFECYCLE', job['name'], json.dumps(delta, sort_keys=True))
    return row


async def _retry(owner, authority, db, job, row):
    if row is None:
        return  # #140222: a suppressed fire is gated before admission and leaves nothing to retry
    from gateway import session_cron
    from cron.scheduler_authority import run_canonical_job, reconcile_pending
    params = dict(job_id=job['id'], request_id=row['request_id'].rsplit(':', 1)[-1], extra_prompt=None)
    receipt = dict(session_id=row['target_session_id'], admission_id=row['admission_id'])
    expected = await session_cron.operation(authority, 'status', receipt)
    before = (_counts(owner.home, db), len(owner.server.requests), _effects(owner),
              {p.name: p.read_text() for p in (owner.home / 'scripts').glob('*.count')})
    assert await session_cron.operation(authority, 'submit', params) == receipt
    recovered = await session_cron.operation(authority, 'recover', params)
    assert recovered['status'] == 'terminal' and recovered['result'] == expected['result']
    result = await asyncio.to_thread(run_canonical_job, job, execution_id=params['request_id'])
    assert list(result) == expected['result']
    # This retry leaves a journal but the finished executions ledger suppresses tail replay.
    await asyncio.to_thread(reconcile_pending)
    await _settled(authority)
    assert (_counts(owner.home, db), len(owner.server.requests), _effects(owner),
            {p.name: p.read_text() for p in (owner.home / 'scripts').glob('*.count')}) == before


def test_gated_ticks_end_rows_retain_receipts_and_never_replay(owner):
    jobs = _jobs(owner.home)

    async def probe():
        _, authority, db = await _serve(owner.home)
        saved = []
        try:
            for changed in ('steady', 'steady', 'changed', 'changed'):
                (owner.home / 'monitor-value').write_text(changed)
                active = len(saved) in (0, 2)
                row = await _fire(owner, authority, db, jobs['monitor'], script='monitor', agent=active, suppressed=not active)
                saved.append((jobs['monitor'], row))
            for name, script, active, suppressed in (
                ('gate', 'gate', False, True), ('gate', 'gate', False, True),
                ('wake', 'wake', True, False), ('real', None, True, False),
                ('no_agent', 'report', False, False),
            ):
                row = await _fire(owner, authority, db, jobs[name], script=script, agent=active, suppressed=suppressed)
                if row:
                    saved.append((jobs[name], row))
            for job, row in saved:
                await _retry(owner, authority, db, job, row)
            counts = _counts(owner.home, db)
        finally:
            _stop(authority, db)
        # Fresh authority/epoch and DB handle, with exactly the persisted receipts.
        _, authority, db = await _serve(owner.home)
        try:
            await _settled(authority)
            assert _counts(owner.home, db) == counts
            for job, row in saved:
                await _retry(owner, authority, db, job, row)
            await _fire(owner, authority, db, jobs['gate'], script='gate', suppressed=True)
            await _fire(owner, authority, db, jobs['no_agent'], script='report')
        finally:
            _stop(authority, db)

    asyncio.run(probe())


def _ungated_submit(job, **kwargs):
    """What a firer without the pre-admission gate does: submit, and let the owner gate."""
    from cron import scheduler_authority
    return scheduler_authority.run_canonical_job(job, **kwargs)


def test_stalled_suppressed_end_releases_dispatch_guard(owner, monkeypatch):
    import threading
    import time
    from cron import scheduler, scheduler_pregate
    # The admitted-then-suppressed path an owner without the pre-admission gate still takes (#140222).
    monkeypatch.setattr(scheduler_pregate, 'pregate_and_submit', _ungated_submit)
    jobs = _jobs(owner.home)
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    calls = []

    async def probe():
        _, authority, db = await _serve(owner.home)
        end = db.sessions.end

        def stalled(session_id, reason):
            calls.append(session_id)
            entered.set()
            release.wait(5)
            try:
                return end(session_id, reason)
            finally:
                finished.set()

        monkeypatch.setattr(db.sessions, 'end', stalled)
        monkeypatch.setattr(scheduler, '_cron_cleanup_timeout_seconds', lambda: 0.02)
        try:
            _make_due(jobs['gate']['id'])
            start = time.monotonic()
            assert await asyncio.to_thread(scheduler.tick, verbose=False) == 1
            assert time.monotonic() - start < 2
            await _settled(authority)
            assert entered.is_set() and len(calls) == 1
            assert jobs['gate']['id'] not in scheduler.get_running_job_ids()
            release.set()
            assert await asyncio.to_thread(finished.wait, 2)
            assert _counts(owner.home, db)['open_sessions'] == 0
            await _fire(owner, authority, db, jobs['gate'], script='gate', suppressed=True, fallback=True)
            assert len(calls) == 2
        finally:
            release.set()
            await asyncio.to_thread(finished.wait, 2)
            _stop(authority, db)

    asyncio.run(probe())


def test_settled_suppressed_fire_can_be_pruned_with_exact_retry_tombstone(owner, monkeypatch):
    from cron import scheduler_pregate
    from gateway.session_results import admission_result
    from gateway.session_authority import admission_row
    # The admitted-then-suppressed path an owner without the pre-admission gate still takes (#140222).
    monkeypatch.setattr(scheduler_pregate, 'pregate_and_submit', _ungated_submit)
    jobs = _jobs(owner.home)

    async def probe():
        _, authority, db = await _serve(owner.home)
        try:
            row = await _fire(owner, authority, db, jobs['gate'], script='gate', suppressed=True, fallback=True)
            row = admission_row(db.admissions.get(admission_id=row['admission_id']))
            sid = row['target_session_id']
            result = admission_result(db, row['admission_id'])
            assert raw_holder(db)._execute_write(lambda conn: conn.execute('PRAGMA foreign_keys').fetchone()[0]) == 1
            assert (await asyncio.to_thread(db.maintenance.prune_sessions, older_than_days=None,
                                           media_root=str(owner.home / 'media'))).count == 1
            assert db.sessions.get(sid) is None
            assert _counts(owner.home, db) == _NOTHING
            with raw_holder(db)._read_ctx() as conn:
                assert conn.execute('PRAGMA foreign_key_check').fetchall() == []
            replay, _created = db.admissions.admit(epoch=authority.epoch, principal_id=row['principal_id'],
                                         session_id=sid, request_id=row['request_id'], payload=row['payload'])
            assert replay.status == 'terminal' and replay.admission_id == row['admission_id']
            retained = admission_result(db, row['admission_id'])
            assert retained['result']['cron_result'] == result['result']['cron_result']
            assert retained['result']['messages'] == []
            assert retained['usage'] == result['usage']
            assert (owner.home / 'scripts' / 'gate.count').read_text() == '1'
            assert owner.server.requests == []
        finally:
            _stop(authority, db)

    asyncio.run(probe())


def _tick_counts(owner, authority, db, job, value):
    """One scheduler tick of *job* with the monitor source answering *value*."""
    from cron import scheduler

    async def tick():
        (owner.home / 'monitor-value').write_text(value)
        _make_due(job['id'])
        assert await asyncio.to_thread(scheduler.tick, verbose=False) == 1
        await _settled(authority)
        return _counts(owner.home, db)
    return tick()


def _grew(counts, by):
    return dict(counts, **{k: counts[k] + by for k in ('sessions', 'receipts', 'admissions', 'routing')})


def test_unchanged_monitor_ticks_admit_nothing_and_a_change_runs_the_agent_once(owner, monkeypatch):
    """#140222: the monitor gate runs before admission as a pure observation; the owner commits the
    change only when it accepts the run, so a refused admission or an edited job loses nothing."""
    from cron import jobs as cron_jobs, scheduler
    jobs = _jobs(owner.home)
    monitor = jobs['monitor']
    counter = owner.home / 'scripts' / 'monitor.count'

    def asked():
        return len(owner.server.requests)

    def changed_runs(requests):
        return [json.dumps(r) for r in owner.server.requests[requests:] if 'MONITOR CHANGE DETECTED' in json.dumps(r)]

    async def probe():
        runner, authority, db = await _serve(owner.home)
        try:
            baseline = await _tick_counts(owner, authority, db, monitor, 'steady')  # first sight runs the agent
            requests = asked()
            for _ in range(3):
                assert await _tick_counts(owner, authority, db, monitor, 'steady') == baseline
            assert asked() == requests and counter.read_text() == '4'
            # A change the owner refuses (draining) is not consumed: the next healthy tick runs it.
            runner._draining = True
            await _tick_counts(owner, authority, db, monitor, 'moved')
            runner._draining = False
            assert asked() == requests
            after = await _tick_counts(owner, authority, db, monitor, 'moved')
            assert after == _grew(baseline, 1) and changed_runs(requests), 'refused change was lost'
            assert counter.read_text() == '6', 'the monitor source ran again owner-side'
            # A workdir edit between the firer's gates and admission: the owner re-checks against the
            # pre-fire baseline, so the change still runs once.
            real, edits = scheduler._apply_monitor_gate, []

            def gate_then_edit(*args, **kwargs):  # the firer's gate runs first, then the user edits
                outcome = real(*args, **kwargs)
                if not edits:
                    edits.append(cron_jobs.update_job(monitor['id'], {'workdir': str(owner.home)}))
                return outcome
            monkeypatch.setattr(scheduler, '_apply_monitor_gate', gate_then_edit)
            requests = asked()
            edited = await _tick_counts(owner, authority, db, monitor, 'again')
            assert edited == _grew(after, 1) and changed_runs(requests), 'workdir edit lost the change'
            monkeypatch.setattr(scheduler, '_apply_monitor_gate', real)
            assert await _tick_counts(owner, authority, db, monitor, 'again') == edited
            # Overlapping fires (a claim expired): another run publishes the same change between this
            # run's gate and its owner-side commit. The compare fails, so this run is stale: it ends
            # before inference instead of alerting twice, and leaves the newer state alone.
            from cron.monitor import _persist_monitor_state

            def gate_then_overlap(*args, **kwargs):
                outcome = real(*args, **kwargs)
                staged = args[4] if len(args) > 4 else kwargs.get('staged')
                if staged:
                    _persist_monitor_state(monitor['id'], staged[0]['hash'], staged[0]['output'])
                return outcome
            monkeypatch.setattr(scheduler, '_apply_monitor_gate', gate_then_overlap)
            requests = asked()
            await _tick_counts(owner, authority, db, monitor, 'overlap')
            assert asked() == requests, 'a stale overlapping run alerted again'
            monkeypatch.setattr(scheduler, '_apply_monitor_gate', real)
            assert await _tick_counts(owner, authority, db, monitor, 'overlap') and asked() == requests
            # Reverse order: the expired fire A reaches its commit before the valid replacement B. A
            # no longer owns the claim, so it neither publishes nor alerts; B alerts once.
            import threading
            from datetime import timedelta
            from cron.scheduler_provider import InProcessCronScheduler
            provider, entered, release = InProcessCronScheduler(), threading.Event(), threading.Event()

            def gate_then_pause(*args, **kwargs):
                outcome = real(*args, **kwargs)
                if not entered.is_set():
                    entered.set()
                    release.wait(30)
                return outcome
            monkeypatch.setattr(scheduler, '_apply_monitor_gate', gate_then_pause)
            # Twice: as is, then with the monitor source edited while A waits (A's owner rechecks it,
            # and that recheck commits under A's claim too).
            for value, edit_source in (('reverse', False), ('reverse-edited', True)):
                entered.clear()
                release.clear()
                (owner.home / 'monitor-value').write_text(value)
                requests = asked()
                first = asyncio.create_task(asyncio.to_thread(provider.fire_claimed,
                                                              provider.claim_fire(monitor['id'], manual=True)))
                try:
                    assert await asyncio.to_thread(entered.wait, 15)
                    claim = cron_jobs.get_job(monitor['id'])['fire_claim']
                    claim['at'] = (cron_jobs._hermes_now() - timedelta(hours=1)).isoformat()
                    cron_jobs.update_job(monitor['id'], {'fire_claim': claim})
                    if edit_source:
                        scripts = owner.home / 'scripts'
                        (scripts / 'other.py').write_text((scripts / 'monitor.py').read_text())
                        cron_jobs.update_job(monitor['id'], {'monitor_script': 'other.py'})
                    replacement = provider.claim_fire(monitor['id'], manual=True)
                    assert replacement
                finally:
                    release.set()
                await first
                await _settled(authority)
                assert asked() == requests, f'the expired fire alerted ({value})'
                monkeypatch.setattr(scheduler, '_apply_monitor_gate', real)
                await asyncio.to_thread(provider.fire_claimed, replacement)
                await _settled(authority)
                assert len(changed_runs(requests)) == 1, f'the valid replacement lost the alert ({value})'
                monkeypatch.setattr(scheduler, '_apply_monitor_gate', gate_then_pause)
            monkeypatch.setattr(scheduler, '_apply_monitor_gate', real)
            # Unclaimed fire, jobs.json write denied while publishing the hash: still alerts once.
            from cron import monitor as cron_monitor
            real_stage, denied = cron_jobs._stage_jobs_payload, []

            def deny(dest, rows):
                if cron_monitor.hash_monitor_output('disk') in str(rows) and not denied:
                    denied.append(dest)
                    raise OSError('jobs.json is not writable')
                return real_stage(dest, rows)
            (owner.home / 'monitor-value').write_text('disk')
            monkeypatch.setattr(cron_jobs, '_stage_jobs_payload', deny)
            requests = asked()
            await asyncio.to_thread(scheduler.run_job, cron_jobs.get_job(monitor['id']))
            await _settled(authority)
            monkeypatch.setattr(cron_jobs, '_stage_jobs_payload', real_stage)
            assert denied and len(changed_runs(requests)) == 1, 'a jobs.json write failure dropped the alert'
        finally:
            _stop(authority, db)

    asyncio.run(probe())


def test_an_admitted_identity_is_never_gated_again(owner, monkeypatch):
    """Gates run once per fire, only for an owner that says it reads their output on this connection."""
    from contextlib import asynccontextmanager
    from cron import executions, scheduler
    from gateway import session_cron
    from hermes_cli import gateway_client
    jobs = _jobs(owner.home)
    gate_count = owner.home / 'scripts' / 'gate.count'

    async def probe():
        runner, authority, db = await _serve(owner.home)
        try:
            # A booked suppressed fire retried with its ledger id: observed, never gated or run again.
            await _fire(owner, authority, db, jobs['gate'], script='gate', suppressed=True)
            row = executions.list_executions(job_id=jobs['gate']['id'])[0]
            counts, requests = _counts(owner.home, db), len(owner.server.requests)
            _script(owner.home, 'gate.py', 'print(\'{"wakeAgent": true}\')')
            result = await asyncio.to_thread(scheduler.run_job, jobs['gate'], execution_id=row['id'])
            assert result[2] == scheduler.SILENT_MARKER, result
            assert gate_count.read_text() == '1' and len(owner.server.requests) == requests
            assert dict(_counts(owner.home, db), journals=0) == dict(counts, journals=0)
            _script(owner.home, 'gate.py', 'print(\'{"wakeAgent": false}\')')
            # An admitted wake fire retried: the existing receipt answers, the script does not rerun.
            admitted = await _fire(owner, authority, db, jobs['wake'], script='wake', agent=True)
            ran = (owner.home / 'scripts' / 'wake.count').read_text()
            result = await asyncio.to_thread(scheduler.run_job, jobs['wake'],
                                             execution_id=admitted['request_id'].rsplit(':', 1)[-1])
            assert result[2] == 'agent done' and (owner.home / 'scripts' / 'wake.count').read_text() == ran
            # A refused fire whose journal survived its finished ledger row: an exact retry returns
            # the recorded refusal; the finished row wins over the journal, so no agent starts.
            from cron.scheduler_authority import journal_path
            runner._draining = True
            _make_due(jobs['wake']['id'])
            await asyncio.to_thread(scheduler.tick, verbose=False)
            await _settled(authority)
            runner._draining = False
            refused = next(r for r in executions.list_executions(job_id=jobs['wake']['id']) if r['status'] == 'failed')
            journal = journal_path(jobs['wake']['id'], refused['id'])
            journal.parent.mkdir(parents=True, exist_ok=True)
            journal.write_text(json.dumps({'params': {'job_id': jobs['wake']['id'], 'request_id': refused['id'],
                                                      'extra_prompt': None},
                                           'receipt': None, 'refusal': [False, 'refused', '', 'draining']}))
            requests = len(owner.server.requests)
            result = await asyncio.to_thread(scheduler.run_job, jobs['wake'], execution_id=refused['id'])
            assert tuple(result) == (False, 'refused', '', 'draining') and len(owner.server.requests) == requests
            journal.unlink()  # the retained file was this case's setup, not a fire's
            # The snapshot write never holds the jobs lock: a due scan finishes while it is paused.
            import threading
            from pathlib import Path
            from cron import jobs as cron_jobs, monitor as cron_monitor
            snapshot = cron_monitor._snapshot_path(jobs['monitor']['id']).name
            entered, release, real_write = threading.Event(), threading.Event(), Path.write_text

            def paused_write(self, *args, **kwargs):
                if self.name.startswith(snapshot) and not entered.is_set():
                    entered.set()
                    release.wait(30)
                return real_write(self, *args, **kwargs)
            monkeypatch.setattr(Path, 'write_text', paused_write)
            (owner.home / 'monitor-value').write_text('locked')
            _make_due(jobs['monitor']['id'])
            ticking = asyncio.create_task(asyncio.to_thread(scheduler.tick, verbose=False))
            try:
                assert await asyncio.to_thread(entered.wait, 30)
                scan = threading.Thread(target=cron_jobs.get_due_jobs, daemon=True)
                scan.start()
                await asyncio.to_thread(scan.join, 5)
                assert not scan.is_alive(), 'get_due_jobs waited on the snapshot write'
            finally:
                release.set()
                monkeypatch.setattr(Path, 'write_text', real_write)
            await ticking
            await _settled(authority)
            # A monitor + wake-script job: a change the script suppresses (wakeAgent=false) is still
            # stored, as on main, so changing back alerts and an unchanged value does not.
            mid = jobs['monitor']['id']
            cron_jobs.update_job(mid, {'script': jobs['gate']['script']})
            requests = len(owner.server.requests)
            await _tick_counts(owner, authority, db, jobs['monitor'], 'mixed')
            assert len(owner.server.requests) == requests
            _script(owner.home, 'gate.py', 'print(\'{"wakeAgent": true}\')')
            await _tick_counts(owner, authority, db, jobs['monitor'], 'mixed')
            assert len(owner.server.requests) == requests, 'an unchanged value woke the agent'
            await _tick_counts(owner, authority, db, jobs['monitor'], 'locked')
            assert len(owner.server.requests) > requests, 'the reversal did not alert'
            _script(owner.home, 'gate.py', 'print(\'{"wakeAgent": false}\')')
            cron_jobs.update_job(mid, {'script': None})
            # Over a connection: an owner that does not affirm it reads forwarded output (an older
            # owner, or a remote one that cannot see this firer's journal) gets an ungated submission
            # (it gates and ends the row itself); one that affirms gets none.
            loop, legacy = asyncio.get_running_loop(), []

            class Connection:
                async def rpc(self, method, **params):
                    hidden = [m.rename(m.with_suffix('.hidden')) for m in
                              (owner.home / 'cron' / 'admissions').glob('*.pregate')] if legacy[:1] in (['remote'], ['stale']) else []
                    if legacy == ['stale']:  # a leftover marker in the remote owner's own home
                        for m in hidden:
                            m.with_suffix('.pregate').write_text('leftover')
                    answer = await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(
                        session_cron.operation(authority, method.split('.', 1)[1], params), loop))
                    for m in hidden:
                        m.with_suffix('.pregate').unlink(missing_ok=True)
                        m.rename(m.with_suffix('.pregate'))
                    return {k: v for k, v in answer.items() if not (legacy == [True] and k == 'consumes_prepared')}

            @asynccontextmanager
            async def connect(*_a, **_k):
                yield Connection()
            monkeypatch.setattr(session_cron, 'owner_for_home', lambda home: None)
            monkeypatch.setattr(gateway_client, 'connect_gateway', connect)
            legacy.append(True)
            await _fire(owner, authority, db, jobs['gate'], script='gate', suppressed=True, fallback=True)
            legacy[0] = 'remote'  # a current owner on another machine: it never sees our journal
            await _fire(owner, authority, db, jobs['gate'], script='gate', suppressed=True, fallback=True)
            legacy[0] = 'stale'  # ...even with a stale marker for the same pair in its home: no nonce echo
            await _fire(owner, authority, db, jobs['gate'], script='gate', suppressed=True, fallback=True)
            legacy.clear()
            await _fire(owner, authority, db, jobs['gate'], script='gate', suppressed=True)
        finally:
            _stop(authority, db)

    asyncio.run(probe())
    # A job edited between the firer's gates and admission: only the edited check runs again.
    from cron.scheduler_authority import journal_path
    from cron.scheduler_pregate import _gate_inputs, owner_prepared
    job = dict(jobs['wake'], monitor_script='monitor.py')
    journal = journal_path(job['id'], 'edited')
    journal.parent.mkdir(parents=True, exist_ok=True)
    state = {'hash': 'h', 'output': 'o', 'baseline': None}
    journal.write_text(json.dumps({'params': {'job_id': job['id'], 'request_id': 'edited', 'extra_prompt': None},
                                   'prepared': {'monitor_context': 'CHANGE', 'monitor_state': state,
                                                'prerun_script': [True, 'old'], 'gate_inputs': _gate_inputs(job)}}))
    owner_run = (None, 'sid', job['id'], 'edited')
    assert owner_prepared(owner_run, job, None) == {'monitor_context': 'CHANGE', 'monitor_state': state,
                                                    'claim_by': None, 'prerun_script': [True, 'old'],
                                                    'monitor_ok': True}
    edited = owner_prepared(owner_run, dict(job, script='gate.py'), None)
    assert edited['monitor_ok'] and edited['prerun_script'] is None
    assert owner_prepared(owner_run, dict(job, monitor_script='other.py'), None)['monitor_ok'] is False


def test_stale_suppressed_fires_are_reaped_with_their_receipts(owner, monkeypatch):
    """A suppressed fire that ended past the retry horizon is deleted by the owner's suppressed cron
    reap, its creation receipt and API binding retired with it, so N such fires leave 0 receipts; a
    fire that ran, and a suppressed fire that ended inside the horizon, stay."""
    from cron import scheduler_pregate
    from persistence.sqlite.conversation._store.local import API_BINDING_PREFIX
    # The admitted-then-suppressed path an owner without the pre-admission gate still takes (#140222).
    monkeypatch.setattr(scheduler_pregate, 'pregate_and_submit', _ungated_submit)
    jobs = _jobs(owner.home)

    async def probe():
        _, authority, db = await _serve(owner.home)
        try:
            suppressed = [await _fire(owner, authority, db, jobs['gate'], script='gate', suppressed=True, fallback=True)
                          for _ in range(3)]
            ran = await _fire(owner, authority, db, jobs['real'], agent=True)
            recent = await _fire(owner, authority, db, jobs['gate'], script='gate', suppressed=True, fallback=True)
            young = await _fire(owner, authority, db, jobs['gate'], script='gate', suppressed=True, fallback=True)
            aged = [row['target_session_id'] for row in (*suppressed, ran)]
            with raw_holder(db)._read_ctx() as conn:
                ran_receipt = conn.execute('SELECT value FROM state_meta WHERE key=?',
                                           (policy_key() + ran['target_session_id'],)).fetchone()[0]

            def age(conn):
                # Past RETRY_HORIZON_S (7 days) from ended_at; ``recent`` ended only 2 days ago.
                for sid, days in [(sid, 8) for sid in aged] + [(recent['target_session_id'], 2)]:
                    conn.execute('UPDATE sessions SET started_at=started_at-?, last_activity_at=last_activity_at-?, '
                                 'ended_at=ended_at-? WHERE id=?', (days * 86400,) * 3 + (sid,))
            raw_holder(db)._execute_write(age)
            reaped = await asyncio.to_thread(db.maintenance.prune_suppressed_cron_sessions,
                                             media_root=str(owner.home / 'media'))
            assert sorted(reaped) == sorted(row['target_session_id'] for row in suppressed)
            with raw_holder(db)._read_ctx() as conn:
                for row in suppressed:
                    sid = row['target_session_id']
                    assert db.sessions.get(sid) is None
                    for key in (policy_key() + sid, API_BINDING_PREFIX + sid):
                        assert conn.execute('SELECT 1 FROM state_meta WHERE key=?', (key,)).fetchone() is None
                assert conn.execute('SELECT value FROM state_meta WHERE key=?',
                                    (policy_key() + ran['target_session_id'],)).fetchone()[0] == ran_receipt
            assert db.sessions.get(ran['target_session_id']).end_reason != 'cron_suppressed'
            assert db.sessions.get(young['target_session_id']) is not None
            assert db.sessions.get(recent['target_session_id']) is not None
            # Only the kept fires' receipts remain: the run and the two suppressed fires inside the horizon.
            assert _counts(owner.home, db)['receipts'] == 3
        finally:
            _stop(authority, db)

    asyncio.run(probe())


def test_suppressed_cron_reap_reclaims_its_tombstones_past_the_horizon(owner, monkeypatch):
    """The reap's deletion tombstones (terminal admission, identity pointer, compacted result, sweep
    marker) are reclaimed by a later reap pass once retired past the retry horizon, even a pass that
    deletes nothing, so auto_prune is not needed to bound them; a user delete's marker and a live
    fire's admission and result stay."""
    from cron import scheduler_pregate
    from persistence.sqlite.conversation._store.retirement import RETIRED_PREFIX
    from persistence.sqlite.conversation._store.terminal import ADMISSION_PREFIX, RESULT_PREFIX, identity_key
    # The admitted-then-suppressed path an owner without the pre-admission gate still takes (#140222).
    monkeypatch.setattr(scheduler_pregate, 'pregate_and_submit', _ungated_submit)
    jobs = _jobs(owner.home)
    media = str(owner.home / 'media')

    async def probe():
        _, authority, db = await _serve(owner.home)
        try:
            row = await _fire(owner, authority, db, jobs['gate'], script='gate', suppressed=True, fallback=True)
            live = await _fire(owner, authority, db, jobs['gate'], script='gate', suppressed=True, fallback=True)
            sid = row['target_session_id']
            tombstones = (ADMISSION_PREFIX + row['admission_id'], RESULT_PREFIX + row['admission_id'],
                          identity_key(row['principal_id'], sid, row['request_id']), RETIRED_PREFIX + sid)
            fence = RETIRED_PREFIX + 'user-deleted'
            month_ago = time.time() - 30 * 86400
            db.state_meta.set(fence, json.dumps({'retired_at': month_ago}))
            raw_holder(db)._execute_write(lambda conn: conn.execute(
                'UPDATE sessions SET started_at=started_at-?, last_activity_at=last_activity_at-?, '
                'ended_at=ended_at-? WHERE id=?', (8 * 86400,) * 3 + (sid,)))
            assert await asyncio.to_thread(db.maintenance.prune_suppressed_cron_sessions, media_root=media) == (sid,)

            def present():
                with raw_holder(db)._read_ctx() as conn:
                    return {key for key in (*tombstones, fence, RESULT_PREFIX + live['admission_id'])
                            if conn.execute('SELECT 1 FROM state_meta WHERE key=?', (key,)).fetchone()}
            assert present() == {*tombstones, fence, RESULT_PREFIX + live['admission_id']}

            def backdate(conn):  # the reap's tombstones were retired 8 days ago
                conn.execute("UPDATE state_meta SET value=json_set(value, '$.retired_at', ?) "
                             "WHERE json_valid(value) AND json_extract(value, '$.retired_at') IS NOT NULL "
                             "AND key != ?", (time.time() - 8 * 86400, fence))
            raw_holder(db)._execute_write(backdate)
            assert await asyncio.to_thread(db.maintenance.prune_suppressed_cron_sessions, media_root=media) == ()
            assert present() == {fence, RESULT_PREFIX + live['admission_id']}
            assert [r['admission_id'] for r in _admissions(db)] == [live['admission_id']]
            assert db.sessions.get(live['target_session_id']) is not None
        finally:
            _stop(authority, db)

    asyncio.run(probe())


def test_suppressed_fire_swept_past_the_age_floor_still_retries_and_recovers(owner, monkeypatch):
    """A sweep 25 h after a suppressed fire (inside RETRY_HORIZON_S) keeps its row
    and receipt, so exact submit retry, recover and reconcile_pending still resolve it (#155300)."""
    from cron import scheduler_pregate
    # The admitted-then-suppressed path an owner without the pre-admission gate still takes (#140222).
    monkeypatch.setattr(scheduler_pregate, 'pregate_and_submit', _ungated_submit)
    jobs = _jobs(owner.home)

    async def probe():
        _, authority, db = await _serve(owner.home)
        try:
            row = await _fire(owner, authority, db, jobs['gate'], script='gate', suppressed=True, fallback=True)
            sid = row['target_session_id']
            raw_holder(db)._execute_write(lambda conn: conn.execute(
                'UPDATE sessions SET started_at=started_at-25*3600, last_activity_at=last_activity_at-25*3600, '
                'ended_at=ended_at-25*3600 WHERE id=?', (sid,)))
            reaped = await asyncio.to_thread(db.maintenance.prune_suppressed_cron_sessions,
                                             media_root=str(owner.home / 'media'))
            assert sid not in reaped
            assert db.sessions.get(sid) is not None
            with raw_holder(db)._read_ctx() as conn:
                assert conn.execute('SELECT 1 FROM state_meta WHERE key=?', (policy_key() + sid,)).fetchone()
            await _retry(owner, authority, db, jobs['gate'], row)
        finally:
            _stop(authority, db)

    asyncio.run(probe())


def test_gateway_housekeeping_reaps_suppressed_fires_with_auto_prune_off(owner, monkeypatch):
    """The gateway's state.db housekeeping reaps a suppressed fire past the retry horizon on a default
    config (``sessions.auto_prune`` off) and leaves every real conversation alone; the reap runs at
    most once per 24 h per store."""
    from cron import scheduler_pregate
    from gateway.run import _housekeeping_state_db_maintenance
    from hermes_cli.config import load_config
    # The admitted-then-suppressed path an owner without the pre-admission gate still takes (#140222).
    monkeypatch.setattr(scheduler_pregate, 'pregate_and_submit', _ungated_submit)
    jobs = _jobs(owner.home)
    assert not (load_config().get('sessions') or {}).get('auto_prune')
    day = 86400

    def age(conn, sid, days):
        conn.execute('UPDATE sessions SET started_at=started_at-?, last_activity_at=last_activity_at-?, '
                     'ended_at=ended_at-? WHERE id=?', (days * day,) * 3 + (sid,))

    async def probe():
        _, authority, db = await _serve(owner.home)

        def rewind():  # move the throttle stamp 25 h back
            db.state_meta.set('last_suppressed_cron_reap', str(time.time() - 25 * 3600))

        try:
            old, later = [(await _fire(owner, authority, db, jobs['gate'], script='gate', suppressed=True, fallback=True))['target_session_id']
                          for _ in range(2)]
            ran = (await _fire(owner, authority, db, jobs['real'], agent=True))['target_session_id']
            recent = (await _fire(owner, authority, db, jobs['gate'], script='gate', suppressed=True, fallback=True))['target_session_id']
            stamp = time.time() - 200 * day  # past auto_prune's 90-day retention, were it on
            db.maintenance.import_sessions([{
                'id': 'old-chat', 'source': 'telegram', 'started_at': stamp, 'ended_at': stamp + 60,
                'end_reason': 'user_exit', 'model': 'm', 'title': 'old chat',
                'messages': [{'role': 'user', 'content': 'hi', 'timestamp': stamp},
                             {'role': 'assistant', 'content': 'hello', 'timestamp': stamp + 1}]}])
            raw_holder(db)._execute_write(lambda conn: [age(conn, sid, days) for sid, days in
                                                        ((old, 8), (ran, 8), (recent, 2))])
            # The runner's startup maintenance already ran the reap (nothing old then) and stamped it.
            assert db.state_meta.get('last_suppressed_cron_reap')
            transcripts = {sid: owner.home / 'sessions' / f'{sid}.jsonl' for sid in (old, recent)}
            for path in transcripts.values():
                path.write_text('{}\n', encoding='utf-8')
            rewind()
            await asyncio.to_thread(_housekeeping_state_db_maintenance)
            assert db.sessions.get(old) is None
            assert not transcripts[old].exists() and transcripts[recent].exists()
            with raw_holder(db)._read_ctx() as conn:
                assert conn.execute('SELECT 1 FROM state_meta WHERE key=?', (policy_key() + old,)).fetchone() is None
            for sid in (later, ran, recent, 'old-chat'):
                assert db.sessions.get(sid) is not None, sid
            # Throttled: inside 24 h a second pass does no work even once another fire qualifies.
            raw_holder(db)._execute_write(lambda conn: age(conn, later, 8))
            await asyncio.to_thread(_housekeeping_state_db_maintenance)
            assert db.sessions.get(later) is not None
            rewind()
            await asyncio.to_thread(_housekeeping_state_db_maintenance)
            assert db.sessions.get(later) is None
            for sid in (ran, recent, 'old-chat'):
                assert db.sessions.get(sid) is not None, sid
        finally:
            _stop(authority, db)

    asyncio.run(probe())


def test_gateway_housekeeping_never_creates_an_unused_profiles_store(tmp_path, monkeypatch):
    """Housekeeping on a profile that has no state.db yet (an unused multiplexed secondary) must not create one."""
    from gateway.run import _housekeeping_state_db_maintenance
    home = tmp_path / 'unused'
    home.mkdir()
    (home / 'config.yaml').write_text('model:\n  provider: custom\n', encoding='utf-8')
    monkeypatch.setenv('HERMES_HOME', str(home))
    _housekeeping_state_db_maintenance()
    assert not (home / 'state.db').exists()


def test_suppressed_fire_filed_into_the_inbox_survives_the_reap(owner, monkeypatch):
    """A monitor source failure ends its fire cron_suppressed before any agent exists, and its failure
    notice is filed into the Inbox on that message-less row: the reap keeps it, unread, past the
    retry horizon, while a gated fire of the same age goes."""
    from cron import jobs, scheduler, scheduler_pregate
    from gateway.session_inbox import _list
    # The admitted-then-suppressed path an owner without the pre-admission gate still takes (#140222);
    # with the pre-gate active, a broken monitor_script returns before admission and creates no row.
    monkeypatch.setattr(scheduler_pregate, 'pregate_and_submit', _ungated_submit)
    gated = _jobs(owner.home)['gate']
    _script(owner.home, 'broken.py', 'raise SystemExit(3)')
    broken = jobs.create_job(prompt='summarise the change', name='broken monitor', monitor_script='broken.py',
                             schedule='every 1h', deliver='inbox', model='fake-model')

    async def probe():
        _, authority, db = await _serve(owner.home)
        try:
            prior = {r['admission_id'] for r in _admissions(db)}
            _make_due(broken['id'])
            assert await asyncio.to_thread(scheduler.tick, verbose=False) == 1
            await _settled(authority)
            await asyncio.to_thread(scheduler.drain_delivery_queue, {}, None)  # the housekeeping drain
            filed = next(r for r in _admissions(db) if r['admission_id'] not in prior)['target_session_id']
            assert db.sessions.get(filed).end_reason == 'cron_suppressed'
            assert [(i['session_id'], i['unread']) for i in _list(db, 50)['items']] == [(filed, True)]
            plain = (await _fire(owner, authority, db, gated, script='gate', suppressed=True, fallback=True))['target_session_id']
            raw_holder(db)._execute_write(lambda conn: conn.executemany(
                'UPDATE sessions SET started_at=started_at-?, last_activity_at=last_activity_at-?, '
                'ended_at=ended_at-? WHERE id=?', [(8 * 86400,) * 3 + (sid,) for sid in (filed, plain)]))
            assert await asyncio.to_thread(db.maintenance.prune_suppressed_cron_sessions,
                                           media_root=str(owner.home / 'media')) == (plain,)
            assert [(i['session_id'], i['unread']) for i in _list(db, 50)['items']] == [(filed, True)]
        finally:
            _stop(authority, db)

    asyncio.run(probe())
