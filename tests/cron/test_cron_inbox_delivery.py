"""The ``inbox`` deliver target: it passes the scheduler's delivery preflight (filing needs no adapter),
and the Desktop/Web default files only jobs that have a run session to file."""
import json
from types import SimpleNamespace

import pytest

from cron.scheduler_preflight import _preflight_check_delivery


def test_preflight_lets_an_inbox_job_run():
    assert _preflight_check_delivery({"id": "j1", "deliver": "inbox"}) is None
    assert _preflight_check_delivery({"id": "j1", "deliver": "local,inbox", "failure_deliver": "inbox"}) is None


def test_an_unreadable_bot_chat_title_keeps_the_requested_delivery(monkeypatch):
    """Fail closed: if the Bot Chat check cannot answer, the job keeps its own target rather than
    filing a human conversation's turns into the Inbox."""
    from cron import inbox
    from gateway import session_context, session_policy
    import persistence_assembly

    monkeypatch.setattr(session_context, "get_session_env", lambda key: "s1")
    monkeypatch.setattr(session_policy, "active_policy", lambda: SimpleNamespace(source="gui"))

    def boom(*args, **kwargs):
        raise RuntimeError("state.db locked")

    monkeypatch.setattr(persistence_assembly, "open_persistence", boom)
    assert inbox.default_deliver("origin") == "origin"
    assert inbox.default_deliver(None) is None


@pytest.mark.parametrize("no_agent", [False, True])
def test_a_desktop_chat_defaults_only_agent_jobs_to_the_inbox(tmp_path, monkeypatch, no_agent):
    """Script-only reports must be opted into explicitly."""
    from cron import inbox
    from gateway import session_policy
    from tools.cronjob_tools import cronjob
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")
    monkeypatch.setattr(session_policy, "active_policy", lambda: SimpleNamespace(source="gui"))
    monkeypatch.setattr(inbox, "_in_bot_chat", lambda: False)
    script = tmp_path / "probe.py"
    script.write_text("print('ok')\n", encoding='utf-8')
    monkeypatch.setattr("tools.cronjob_tools._validate_cron_script_path", lambda *a, **k: None)
    created = json.loads(cronjob(action="create", schedule="every 1h", name="probe", prompt="Check",
                                 **({"no_agent": True, "script": str(script)} if no_agent else {})))
    assert created["success"] is True, created
    from cron.jobs import load_jobs
    job = next(job for job in load_jobs() if job["id"] == created["job_id"])
    assert (job.get("deliver") == "inbox") is (not no_agent)


def test_script_inbox_requires_explicit_standalone_success_target(tmp_path):
    from cron import jobs
    from tools import cronjob_tools
    script = tmp_path / "probe.py"
    script.write_text("print('ok')\n", encoding='utf-8')

    def call(**kwargs):
        return json.loads(cronjob_tools.registry.dispatch("cronjob_manage", kwargs))

    with jobs.use_cron_store(tmp_path / "cron"), pytest.MonkeyPatch.context() as mp:
        mp.setattr("tools.cronjob_tools._validate_cron_script_path", lambda *a, **k: None)
        for target in ({"deliver": "local,inbox"}, {"failure_deliver": "inbox"}):
            refused = call(action="create", schedule="every 1h", no_agent=True, script=str(script), **target)
            assert refused["success"] is False and "no_agent" in refused["error"], (target, refused)
        assert jobs.load_jobs() == []
        parent = {'HERMES_CRON_SESSION': '1', 'HERMES_CRON_AUTO_DELIVER_PLATFORM': 'telegram',
                  'HERMES_CRON_AUTO_DELIVER_CHAT_ID': '123'}
        mp.setattr('gateway.session_context.get_session_env', parent.get)
        created = call(action="create", schedule="every 1h", no_agent=True, script=str(script), deliver="inbox")
        assert created["success"] and jobs.get_job(created["job_id"])["deliver"] == "inbox"
        assert not jobs.get_job(created['job_id']).get('failure_deliver')
        assert not call(action="update", job_id=created["job_id"], failure_deliver="inbox")["success"]
        agent_job = call(action="create", schedule="every 1h", prompt="Check", deliver="inbox")
        assert agent_job["success"] is True, agent_job
        flipped = call(action="update", job_id=agent_job["job_id"], no_agent=True, script=str(script))
        assert flipped["success"] is False and "no_agent" in flipped["error"], flipped
        assert jobs.get_job(agent_job["job_id"]).get("no_agent") is not True
        assert call(action="update", job_id=agent_job["job_id"], no_agent=True,
                    script=str(script), deliver="inbox")["success"]


@pytest.mark.parametrize('body', ['', 'print("[SILENT]")', 'print(\'{"wakeAgent": false}\')',
                                  'import sys; print("private"); sys.exit("diagnostic")'])
def test_script_inbox_manual_run_keeps_silence_and_errors_local(tmp_path, monkeypatch, body):
    from cron import executions, jobs, scheduler
    from tools import cronjob_tools

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    (tmp_path / 'scripts').mkdir(exist_ok=True)
    (tmp_path / 'scripts' / 'probe.py').write_text(body, encoding='utf-8')
    with jobs.use_cron_store(tmp_path):
        job = jobs.create_job(prompt=None, schedule='every 1h', script='probe.py', no_agent=True, deliver='inbox',
                              origin={'platform': 'local', 'chat_id': 'other'})
        result = cronjob_tools._execute_job_now(job)
        row = executions.latest_execution(job['id'])
        assert result['claimed'] and result['success'] == ('sys.exit' not in body)
        assert 'private' not in str(result) and 'diagnostic' not in str(result)
        assert row['delivery_outcome'] == 'suppressed'
        assert scheduler.drain_delivery_queue({}, None) == 0
        assert scheduler._resolve_delivery_targets(job, for_failure=True) == []
        summary = cronjob_tools._manual_run_completion(
            result, job['id'], 'probe', 'inbox', 0, row['id'], no_agent=True)['summary']
        assert 'delivered' not in summary and 'private' not in summary and 'diagnostic' not in summary


def test_script_inbox_alerts_once_per_failure_without_routing_diagnostics(tmp_path, monkeypatch):
    from cron import incidents, jobs, scheduler

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    scripts = tmp_path / 'scripts'
    scripts.mkdir(exist_ok=True)
    notices = []

    def deliver(job, content, **kwargs):
        assert kwargs['for_failure'] and job['failure_deliver'] == 'telegram:123'
        notices.append(content)

    monkeypatch.setattr(scheduler, '_deliver_result', deliver)
    with jobs.use_cron_store(tmp_path):
        job = jobs.create_job(prompt=None, schedule='every 1h', script='probe.py', no_agent=True,
                              deliver='inbox', failure_deliver='telegram:123')
        # The distinguishing exception can follow a long common traceback.
        prefix = 'traceback line\n' * 20
        for detail, code in [('private A', 1), ('private A', 1), ('private B', 1), ('private B', 2)]:
            (scripts / 'probe.py').write_text(
                f'import sys\nprint({prefix + detail!r}, file=sys.stderr)\nsys.exit({code})\n', encoding='utf-8')
            scheduler.run_one_job(dict(job))
        assert len(notices) == 3, notices
        generic = 'Script failed; see local cron output.'
        assert all(generic in text and 'private' not in text for text in notices)
        rows = incidents.list_incidents()
        assert len(rows) == 3 and all(row['error'] == generic for row in rows)


def test_missing_workdir_at_fire_cannot_become_the_reply_directory(tmp_path, monkeypatch):
    from cron import delivery_queue, jobs, scheduler

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    project = tmp_path / 'project'
    project.mkdir()
    scripts = tmp_path / 'scripts'
    scripts.mkdir(exist_ok=True)
    (scripts / 'probe.py').write_text("print('report')", encoding='utf-8')
    with jobs.use_cron_store(tmp_path):
        job = jobs.create_job(prompt=None, schedule='every 1h', script='probe.py', no_agent=True,
                              deliver='inbox', workdir=str(project))
        project.rmdir()
        assert scheduler.run_one_job(job)
        project.mkdir()
        assert not delivery_queue.claim_next()['job'].get('workdir')


def test_script_completion_uses_claim_and_run_even_if_job_disappears(tmp_path, monkeypatch):
    from cron import jobs
    from tools import cronjob_tools as tool

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    (tmp_path / 'scripts').mkdir(exist_ok=True)
    (tmp_path / 'scripts' / 'probe.py').write_text("print('private report')", encoding='utf-8')
    with jobs.use_cron_store(tmp_path):
        job = jobs.create_job(prompt=None, schedule='every 1h', script='probe.py', no_agent=True, deliver='inbox')
        claimed, error = tool._claim_for_manual_run(job['id'], 'probe')
        assert not error
        monkeypatch.setattr(tool, 'get_job', lambda _: None)
        result = tool._run_claimed_job(claimed)
        assert result['success'] and result['delivery_outcome'] == 'queued'
        monkeypatch.setattr(tool, '_run_session_usage', lambda *_: pytest.fail('no agent session'))
        summary = tool._manual_run_completion(result, job['id'], 'probe', 'inbox', 0,
                                              claimed['execution_id'], no_agent=True)['summary']
        assert 'queued' in summary and 'delivered' not in summary and 'private report' not in summary


def test_direct_job_store_rejects_mixed_script_routes_and_implicit_conversion(tmp_path):
    from cron import jobs

    with jobs.use_cron_store(tmp_path):
        with pytest.raises(ValueError, match='no_agent'):
            jobs.create_job(prompt=None, schedule='every 1h', script='probe.py', no_agent=True, deliver='origin,inbox')
        job = jobs.create_job(prompt='Check', schedule='every 1h', deliver='inbox')
        with pytest.raises(ValueError, match='no_agent'):
            jobs.update_job(job['id'], {'no_agent': True, 'script': 'probe.py'})


@pytest.mark.parametrize('job_id', ['new', 'existing'])
@pytest.mark.parametrize('invalid', [{'deliver': 'inbox,telegram'}, {'failure_deliver': 'local,INBOX'}])
def test_script_inbox_import_rejects_invalid_batch_atomically(tmp_path, job_id, invalid):
    from cron import jobs
    from cron.job_definition import import_job_definitions

    report = dict(no_agent=True, script='probe.py', schedule='every 1h', deliver='inbox', failure_deliver='local')
    with jobs.use_cron_store(tmp_path):
        import_job_definitions({'first': report, 'existing': report}, paused_reason='import')
        before = jobs.load_jobs()
        assert jobs.get_job('existing')['deliver'] == 'inbox'
        with pytest.raises(ValueError, match=f'{job_id}.*no_agent'):
            import_job_definitions({'first': dict(report, name='changed'), job_id: {**report, **invalid}},
                                   paused_reason='import')
        assert jobs.load_jobs() == before


def test_legacy_mixed_route_cannot_forward_the_report_to_origin():
    from cron import scheduler
    from cron.delivery_outcome import _notice_lane

    job = {'id': 'probe', 'execution_id': 'fire', 'no_agent': True, 'deliver': 'origin,inbox',
           'origin': {'platform': 'local', 'chat_id': 'other'}}
    assert scheduler._resolve_delivery_targets(job) == []
    malformed = dict(job, deliver='inbox', failure_deliver='origin,inbox')
    assert scheduler._resolve_delivery_targets(malformed, for_failure=True) == []
    assert _notice_lane(malformed)[0] is None


def test_script_inbox_redacts_title_and_body(monkeypatch):
    from cron import inbox, scheduler

    secret = 'sk-' + 'A' * 32
    job = dict(id='probe', name='Probe ' + secret, no_agent=True, execution_id='fire', deliver='inbox')
    filed = []
    monkeypatch.setattr(inbox, 'file_run', lambda run, text: filed.append((run['name'], text)))
    assert scheduler._deliver_result(job, 'Result ' + secret) is None
    assert secret not in str(filed) and filed[0][0].startswith('Probe ') and filed[0][1].startswith('Result ')


def test_redaction_failure_is_not_an_inbox_report(monkeypatch):
    from cron import inbox, scheduler

    job = {'id': 'probe', 'execution_id': 'fire', 'no_agent': True, 'deliver': 'inbox'}
    monkeypatch.setattr(inbox, 'file_run', lambda *args: pytest.fail('must not file a diagnostic'))
    assert scheduler._deliver_result(job, '[REDACTED - redaction failed]')


def test_a_fire_without_a_run_session_reaches_its_creating_chat(monkeypatch):
    """A fire refused before its run session existed has nothing to file: its notice goes where
    ``origin`` sent it before the Inbox default, not into a second delivery error."""
    from cron import inbox
    from cron.scheduler_delivery import _resolve_delivery_targets
    import persistence_assembly
    monkeypatch.setattr(persistence_assembly, "open_persistence", lambda scope: object())
    monkeypatch.setattr(persistence_assembly, "profile_scope", lambda: None)
    job = {"id": "j1", "deliver": "inbox", "execution_id": "cron:j1:fire-1",
           "origin": {"platform": "local", "chat_id": "local-chat-1"}}

    monkeypatch.setattr(inbox, "_run_session", lambda store, job: None)
    targets = _resolve_delivery_targets(job, for_failure=True)
    assert [(t["platform"], t["chat_id"]) for t in targets] == [("local", "local-chat-1")]

    monkeypatch.setattr(inbox, "_run_session", lambda store, job: "local-run-1")
    assert [t["platform"] for t in _resolve_delivery_targets(job, for_failure=True)] == ["inbox"]
