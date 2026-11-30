"""The ``inbox`` deliver target: it passes the scheduler's delivery preflight (filing needs no adapter),
and the Desktop/Web default files only jobs that have a run session to file."""
import json
from types import SimpleNamespace

import pytest

from hermes_constants import get_hermes_home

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
    script = get_hermes_home() / "scripts" / "probe.py"
    assert script.is_relative_to(tmp_path)
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("print('ok')\n")
    created = json.loads(cronjob(action="create", schedule="every 1h", name="probe", prompt="Check",
                                 **({"no_agent": True, "script": script.name} if no_agent else {})))
    assert created["success"] is True, created
    from cron.jobs import load_jobs
    job = next(job for job in load_jobs() if job["id"] == created["job_id"])
    assert (job.get("deliver") == "inbox") is (not no_agent)


def test_a_script_job_cannot_target_the_inbox(tmp_path):
    """A no_agent fire writes no run session, so ``inbox`` would fail every fire: refused at create
    and at the update that would produce that pairing, with nothing stored."""
    from cron import jobs
    from tools import cronjob_tools
    script = get_hermes_home() / "scripts" / "probe.py"
    assert script.is_relative_to(tmp_path)
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("print('ok')\n")

    def call(**kwargs):
        return json.loads(cronjob_tools.registry.dispatch("cronjob_manage", kwargs))

    with jobs.use_cron_store(tmp_path / "cron"):
        for target in ({"deliver": "inbox"}, {"deliver": "local,inbox"}, {"failure_deliver": "inbox"}):
            refused = call(action="create", schedule="every 1h", no_agent=True, script=script.name, **target)
            assert refused["success"] is False and "no_agent" in refused["error"], (target, refused)
        assert jobs.load_jobs() == []
        agent_job = call(action="create", schedule="every 1h", prompt="Check", deliver="inbox")
        assert agent_job["success"] is True, agent_job
        flipped = call(action="update", job_id=agent_job["job_id"], no_agent=True, script=script.name)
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
