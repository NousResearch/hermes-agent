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
    """A script-only fire writes no run session, so filing it into the Inbox would deliver nothing."""
    from cron import inbox
    from gateway import session_policy
    from tools.cronjob_tools import cronjob
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")
    monkeypatch.setattr(session_policy, "active_policy", lambda: SimpleNamespace(source="gui"))
    monkeypatch.setattr(inbox, "_in_bot_chat", lambda: False)
    script = tmp_path / "probe.py"
    script.write_text("print('ok')\n")
    monkeypatch.setattr("tools.cronjob_tools._validate_cron_script_path", lambda *a, **k: None)
    created = json.loads(cronjob(action="create", schedule="every 1h", name="probe", prompt="Check",
                                 **({"no_agent": True, "script": str(script)} if no_agent else {})))
    assert created["success"] is True, created
    from cron.jobs import load_jobs
    job = next(job for job in load_jobs() if job["id"] == created["job_id"])
    assert (job.get("deliver") == "inbox") is (not no_agent)


def test_a_script_job_cannot_target_the_inbox(tmp_path):
    """A no_agent fire writes no run session, so ``inbox`` would fail every fire: refused at create
    and at the update that would produce that pairing, with nothing stored."""
    from cron import jobs
    from tools import cronjob_tools
    script = tmp_path / "probe.py"
    script.write_text("print('ok')\n")

    def call(**kwargs):
        return json.loads(cronjob_tools.registry.dispatch("cronjob_manage", kwargs))

    with jobs.use_cron_store(tmp_path / "cron"), pytest.MonkeyPatch.context() as mp:
        mp.setattr("tools.cronjob_tools._validate_cron_script_path", lambda *a, **k: None)
        for target in ({"deliver": "inbox"}, {"deliver": "local,inbox"}, {"failure_deliver": "inbox"}):
            refused = call(action="create", schedule="every 1h", no_agent=True, script=str(script), **target)
            assert refused["success"] is False and "no_agent" in refused["error"], (target, refused)
        assert jobs.load_jobs() == []
        agent_job = call(action="create", schedule="every 1h", prompt="Check", deliver="inbox")
        assert agent_job["success"] is True, agent_job
        flipped = call(action="update", job_id=agent_job["job_id"], no_agent=True, script=str(script))
        assert flipped["success"] is False and "no_agent" in flipped["error"], flipped
        assert jobs.get_job(agent_job["job_id"]).get("no_agent") is not True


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


def test_a_filed_preview_is_plain_text_cut_after_cleaning(monkeypatch):
    """Marks are removed before the 280-character cut, so they never use up the preview."""
    from cron import inbox
    from cron.scheduler_failure_copy import generic_failure_notice
    import persistence_assembly
    filed = []
    sessions = SimpleNamespace(patch_model_config_at_tip=lambda sid, patch: filed.append(patch[inbox.INBOX_MARKER]) or sid,
                               set_read=lambda sid, read: None)
    monkeypatch.setattr(persistence_assembly, "open_persistence", lambda scope: SimpleNamespace(sessions=sessions))
    monkeypatch.setattr(persistence_assembly, "profile_scope", lambda: None)
    monkeypatch.setattr(inbox, "_run_session", lambda store, job: "run-1")
    job = {"id": "j1", "name": "Brief"}

    assert inbox.file_run(job, "## Brief\n\n" + "- [**item**](https://example.com/a/long/address)\n" * 80) is None
    assert filed[-1]["preview"].startswith("Brief. item. item. ")
    assert len(filed[-1]["preview"]) > inbox.PREVIEW_CHARS - 6 and not set("*[]#") & set(filed[-1]["preview"])

    notice = generic_failure_notice("Brief", "j1", "Operation interrupted")
    inbox.file_run(job, notice)
    assert filed[-1]["preview"] == " ".join(notice.split())[:inbox.PREVIEW_CHARS].rstrip()


@pytest.mark.parametrize("for_failure,notice,marked", [(True, False, True), (False, False, None), (True, True, None)])
def test_a_queued_result_is_filed_with_its_runs_outcome(monkeypatch, for_failure, notice, marked):
    """Every agent run is delivered from the queue, also after a restart: the row's outcome reaches the filed
    item whatever its text says. A refused send elsewhere is not a failed run."""
    from cron import inbox, scheduler
    from cron.delivery_queue import enqueue, get_status
    import persistence_assembly
    filed = []
    sessions = SimpleNamespace(set_read=lambda sid, read: None, patch_model_config_at_tip=lambda sid, patch: (
        filed.append(patch[inbox.INBOX_MARKER]) or sid))
    monkeypatch.setattr(persistence_assembly, "open_persistence", lambda scope: SimpleNamespace(sessions=sessions))
    monkeypatch.setattr(persistence_assembly, "profile_scope", lambda: None)
    monkeypatch.setattr(inbox, "_run_session", lambda store, job: "run-1")
    job = {"id": "j1", "name": "Audit", "deliver": "inbox", "execution_id": "fire-1",
           **({"_delivery_failure_notice": True} if notice else {})}

    enqueue("fire-1", job, "⚠️ Cron audit completed", for_failure=for_failure)
    assert scheduler.drain_delivery_queue({}, None) == 1
    assert get_status("fire-1")["status"] == "delivered"
    assert [item.get("failed") for item in filed] == [marked]
