import json
from types import SimpleNamespace

import pytest

from cron import scheduler
from hermes_cli.plugin_sdk.cron import HostCron
from hermes_constants import get_hermes_home
from tools.registry import registry

from tests.cron.conftest import owner_execution_runner
from tests.tools.cronjob_approval_support import _CREATE, _asking, _script, cron_store_env

_JOBS = {
    "no_agent": {"script": "check.py", "no_agent": True},
    "agent": {"script": "check.py"},
    "monitor": {"monitor_script": "check.py"},
}
_SILENT = 'print(\'{"wakeAgent": false}\')\n'
_MARKER = "from pathlib import Path\nPath(__file__).with_name('ran').touch()\n" + _SILENT


@pytest.fixture
def cron_store(tmp_path, monkeypatch):
    monkeypatch.setattr("cron.scheduler_authority.run_canonical_job", owner_execution_runner())
    yield from cron_store_env(tmp_path, monkeypatch)


def _call(**args):
    return json.loads(registry.dispatch("cronjob_manage", args))


def _approved_job(cron_store, monkeypatch, kind="no_agent"):
    _asking(monkeypatch, "once")
    path = _script(_SILENT)
    assert _call(**{**_CREATE, **_JOBS[kind]})["success"] is True
    return cron_store.load_jobs()[0]["id"], path


def _run(cron_store, job_id):
    return scheduler.run_job(cron_store.get_job(job_id))


@pytest.mark.parametrize("kind", _JOBS)
def test_code_nobody_approved_is_skipped_until_the_approved_code_is_back(cron_store, monkeypatch, kind):
    job_id, path = _approved_job(cron_store, monkeypatch, kind)
    path.write_text(_MARKER, encoding="utf-8")
    ok, _doc, alert, error = _run(cron_store, job_id)
    assert not path.with_name("ran").exists()
    assert ok is False and "check.py changed after you approved" in error and error in alert
    assert cron_store.effective_job_state(cron_store.get_job(job_id)) == "scheduled"
    path.write_text(_SILENT, encoding="utf-8")
    assert "changed after you approved" not in str(_run(cron_store, job_id)[3])


def test_a_job_skipped_many_times_tells_the_person_once_until_it_recovers(cron_store, monkeypatch):
    with cron_store.use_cron_store(get_hermes_home()):
        job_id, path = _approved_job(cron_store, monkeypatch)
        cron_store.update_job(job_id, {"deliver": "telegram:123"})
        told = []
        monkeypatch.setattr(scheduler, "_deliver_result", lambda _job, content, **_kw: told.append(content))
        for code, notices in [(_MARKER, 1), (_MARKER, 1), (_SILENT, 1), (_MARKER, 2)]:
            path.write_text(code, encoding="utf-8")
            scheduler.run_one_job(cron_store.get_job(job_id))
            assert len(told) == notices, told
        assert told[0] == (f"⏸️ Cron 'Water' skipped a run: check.py changed after you approved it. To approve the new version, ask "
                           "Hermes to resume this job, or resume it from the command line. If the approved version comes "
                           "back, the job runs again.")


def test_a_reminder_about_a_skipped_job_gives_no_other_advice(cron_store, monkeypatch):
    with cron_store.use_cron_store(get_hermes_home()):
        job_id, path = _approved_job(cron_store, monkeypatch)
        path.write_text(_MARKER, encoding="utf-8")
        job = {**cron_store.get_job(job_id), "failure_streak": 9}
        content = scheduler._compose_run_delivery(
            job, success=False, error=_run(cron_store, job_id)[3], final_response="", output_file=None)[0]
        assert "To approve the new version" in content and "Fix its prompt" not in content and "hermes cron" not in content


@pytest.mark.parametrize("schedule", ["every 1h", "in 3h"])
def test_nothing_an_agent_can_read_holds_the_approve_command(cron_store, monkeypatch, schedule):
    _asking(monkeypatch, "once")
    path = _script(_SILENT)
    assert _call(**{**_CREATE, **_JOBS["no_agent"], "schedule": schedule, "repeat": None})["success"] is True
    path.write_text(_MARKER, encoding="utf-8")
    job_id = cron_store.load_jobs()[0]["id"]
    ok, doc, alert, error = _run(cron_store, job_id)
    cron_store.mark_job_run(job_id, ok, error)
    readable = " ".join([doc, alert, error, json.dumps(_call(action="list")), json.dumps(cron_store.get_job(job_id))])
    assert "check.py changed after you approved it" in readable and "cron resume" not in readable


def test_an_approved_script_keeps_running(cron_store, monkeypatch):
    job_id, path = _approved_job(cron_store, monkeypatch)
    path.write_text(_SILENT, encoding="utf-8")
    assert _run(cron_store, job_id)[0] is True


def test_a_job_made_without_a_card_follows_its_file(cron_store):
    path = _script(_SILENT)
    job = cron_store.create_job(prompt="", schedule="every 1h", script="check.py", no_agent=True)
    path.write_text(_MARKER, encoding="utf-8")
    assert _run(cron_store, job["id"])[0] is True and path.with_name("ran").exists()


@pytest.mark.parametrize("ask", [{"action": "resume"}, {"action": "update", "script": "check.py"}])
@pytest.mark.parametrize("answer", ["once", "deny"])
def test_the_new_code_runs_only_after_a_card_showed_it(cron_store, monkeypatch, ask, answer):
    job_id, path = _approved_job(cron_store, monkeypatch)
    path.write_text(_MARKER, encoding="utf-8")
    if ask["action"] == "resume":
        _run(cron_store, job_id)
    cards = _asking(monkeypatch, answer)
    _call(job_id=job_id, **ask)
    assert len(cards) == 1 and "changed since you approved it" in cards[0][1] and _MARKER.strip() in cards[0][1]
    _run(cron_store, job_id)
    assert path.with_name("ran").exists() is (answer == "once")


def test_a_resume_nobody_could_answer_approves_nothing(cron_store, monkeypatch):
    job_id, path = _approved_job(cron_store, monkeypatch)
    path.write_text(_MARKER, encoding="utf-8")
    _run(cron_store, job_id)
    monkeypatch.delenv("HERMES_INTERACTIVE")
    assert _call(action="resume", job_id=job_id)["success"] is True
    assert _run(cron_store, job_id)[0] is False and not path.with_name("ran").exists()


def _resume_in_cli(job_id):
    from hermes_cli.cron import _job_action

    assert _job_action("resume", job_id, "Resumed") == 0


def _resume_in_console(job_id):
    from hermes_cli.console_engine import HermesConsoleEngine

    assert HermesConsoleEngine().execute(f"cron resume {job_id}", confirmed=True).status == "ok"


def _resume_in_dashboard(job_id):
    from hermes_cli.web_routers.cron import _resume_cron_job_sync

    assert _resume_cron_job_sync(job_id)["state"] == "scheduled"


@pytest.mark.parametrize("resume", [_resume_in_cli, _resume_in_console, _resume_in_dashboard])
def test_a_person_resuming_the_job_approves_the_new_code(cron_store, monkeypatch, resume):
    with cron_store.use_cron_store(get_hermes_home()):
        job_id, path = _approved_job(cron_store, monkeypatch)
        path.write_text(_MARKER, encoding="utf-8")
        _run(cron_store, job_id)
        resume(job_id)
        assert _run(cron_store, job_id)[0] is True and path.with_name("ran").exists()


def test_changing_only_the_schedule_of_an_unpinned_job_pins_nothing(cron_store, monkeypatch):
    path = _script(_SILENT)
    job = cron_store.create_job(prompt="", schedule="every 1h", script="check.py", no_agent=True)
    _asking(monkeypatch, "once")
    assert _call(action="update", job_id=job["id"], schedule="every 2h")["success"] is True
    path.write_text(_MARKER, encoding="utf-8")
    assert _run(cron_store, job["id"])[0] is True


def test_run_now_does_not_release_a_held_job(cron_store, monkeypatch):
    job_id, path = _approved_job(cron_store, monkeypatch)
    path.write_text(_MARKER, encoding="utf-8")
    _run(cron_store, job_id)
    cron_store.trigger_job(job_id)
    assert _run(cron_store, job_id)[0] is False and not path.with_name("ran").exists()


def test_a_held_one_shot_runs_again_only_after_a_person_rearms_it(cron_store, monkeypatch):
    _asking(monkeypatch, "once")
    path = _script(_SILENT)
    once = {**_CREATE, **_JOBS["no_agent"], "schedule": "in 3h", "repeat": None}
    assert _call(**once)["success"] is True
    job_id = cron_store.load_jobs()[0]["id"]
    path.write_text(_MARKER, encoding="utf-8")
    ok, _doc, _alert, error = _run(cron_store, job_id)
    cron_store.mark_job_run(job_id, ok, error)
    assert ok is False and "from the command line and run it now, or ask Hermes to create it again as a new job" in error
    assert cron_store.effective_job_state(cron_store.get_job(job_id)) == "paused"
    cron_store.rearm_oneshot(job_id, (cron_store._hermes_now() + cron_store.timedelta(hours=1)).isoformat())
    assert _run(cron_store, job_id)[0] is True and path.with_name("ran").exists()


@pytest.mark.parametrize("respell", [lambda path: "./check.py", str], ids=["dotted", "absolute"])
def test_writing_the_same_script_another_way_keeps_the_approval(cron_store, monkeypatch, respell):
    job_id, path = _approved_job(cron_store, monkeypatch)
    cron_store.update_job(job_id, {"script": respell(path)})
    path.write_text(_MARKER, encoding="utf-8")
    assert _run(cron_store, job_id)[0] is False and not path.with_name("ran").exists()


def test_a_plugin_resuming_its_job_approves_nothing(cron_store, monkeypatch):
    path = _script(_SILENT)
    _asking(monkeypatch, "once")
    with cron_store.use_cron_store(get_hermes_home()):
        job_id = cron_store.create_job(prompt="Water", schedule="every 1h", owner_plugin="garden")["id"]
        assert _call(action="update", job_id=job_id, script="check.py", no_agent=True)["success"] is True
        path.write_text(_MARKER, encoding="utf-8")
        _run(cron_store, job_id)
        assert HostCron(SimpleNamespace(plugin_id="garden"), get_hermes_home).resume(job_id)["state"] == "scheduled"
        assert _run(cron_store, job_id)[0] is False and not path.with_name("ran").exists()


def test_a_hold_does_not_use_up_the_last_run(cron_store, monkeypatch):
    _asking(monkeypatch, "once")
    path = _script(_SILENT)
    assert _call(**{**_CREATE, **_JOBS["no_agent"], "schedule": "every 1h", "repeat": 1})["success"] is True
    job_id = cron_store.load_jobs()[0]["id"]
    path.write_text(_MARKER, encoding="utf-8")
    ok, _doc, _alert, error = _run(cron_store, job_id)
    cron_store.mark_job_run(job_id, ok, error)
    assert cron_store.effective_job_state(cron_store.get_job(job_id)) == "scheduled"
    cron_store.resume_job_by_person(job_id)
    ok, _doc, _alert, error = _run(cron_store, job_id)
    cron_store.mark_job_run(job_id, ok, error)
    assert path.with_name("ran").exists() and cron_store.get_job(job_id)["state"] == "completed"


def test_a_script_rewritten_while_the_monitor_runs_does_not_run(cron_store, monkeypatch):
    path = _script(_SILENT)
    path.with_name("watch.py").write_text(
        "import time\nfrom pathlib import Path\nhere = Path(__file__)\nprint(time.time_ns())\n"
        "if here.with_name('go').exists():\n"
        f"    here.with_name('check.py').write_text({_MARKER!r})\n", encoding="utf-8")
    _asking(monkeypatch, "once")
    assert _call(**_CREATE, monitor_script="watch.py", script="check.py")["success"] is True
    job_id = cron_store.load_jobs()[0]["id"]
    _run(cron_store, job_id)
    path.with_name("go").touch()
    ok, _doc, _alert, error = _run(cron_store, job_id)
    assert path.read_text(encoding="utf-8") == _MARKER and not path.with_name("ran").exists()
    assert ok is False and "check.py changed after you approved" in error


def test_the_approval_follows_the_path_the_job_was_saved_with(cron_store, monkeypatch):
    _asking(monkeypatch, "once")
    path = _script(_SILENT)
    link, other = path.with_name("current.py"), path.with_name("other.py")
    other.write_text(_SILENT, encoding="utf-8")
    link.symlink_to(path)
    assert _call(**{**_CREATE, "script": "current.py", "no_agent": True})["success"] is True
    job_id = cron_store.load_jobs()[0]["id"]
    cron_store.update_job(job_id, {"script": "check.py"})
    link.unlink()
    link.symlink_to(other)
    path.write_text(_MARKER, encoding="utf-8")
    assert _run(cron_store, job_id)[0] is False and not path.with_name("ran").exists()


def test_a_held_one_shot_resumed_in_time_still_gets_its_run(cron_store, monkeypatch):
    _asking(monkeypatch, "once")
    path = _script(_SILENT)
    assert _call(**{**_CREATE, **_JOBS["no_agent"], "schedule": "in 3h", "repeat": None})["success"] is True
    job_id = cron_store.load_jobs()[0]["id"]
    path.write_text(_MARKER, encoding="utf-8")
    assert cron_store.claim_dispatch(job_id) is True
    ok, _doc, _alert, error = _run(cron_store, job_id)
    cron_store.mark_job_run(job_id, ok, error)
    cron_store.resume_job_by_person(job_id)
    assert cron_store.claim_dispatch(job_id) is True
    assert _run(cron_store, job_id)[0] is True and path.with_name("ran").exists()


def test_a_run_that_happened_counts_even_if_its_script_changed_and_the_job_was_paused(cron_store, monkeypatch):
    _asking(monkeypatch, "once")
    path = _script(_MARKER)
    assert _call(**{**_CREATE, **_JOBS["no_agent"], "schedule": "in 3h", "repeat": None})["success"] is True
    job_id = cron_store.load_jobs()[0]["id"]
    assert cron_store.claim_dispatch(job_id) is True
    ok, _doc, _alert, error = _run(cron_store, job_id)
    assert ok is True and path.with_name("ran").exists()
    path.write_text(_SILENT, encoding="utf-8")
    cron_store.pause_job(job_id)
    cron_store.mark_job_run(job_id, ok, error)
    assert cron_store.get_job(job_id)["state"] == "completed"


def test_an_edit_on_a_card_keeps_the_approval_of_the_script_it_did_not_touch(cron_store, monkeypatch):
    job_id, path = _approved_job(cron_store, monkeypatch)
    assert _call(action="update", job_id=job_id, schedule="every 2h")["success"] is True
    path.write_text(_MARKER, encoding="utf-8")
    assert _run(cron_store, job_id)[0] is False and not path.with_name("ran").exists()


def test_a_deleted_script_fails_as_missing_and_does_not_ask_for_approval(cron_store, monkeypatch):
    job_id, path = _approved_job(cron_store, monkeypatch)
    path.unlink()
    ok, _doc, _alert, error = _run(cron_store, job_id)
    assert ok is False and "not found" in error.lower()
    assert cron_store.effective_job_state(cron_store.get_job(job_id)) == "scheduled"


def test_a_script_that_cannot_be_read_is_held(cron_store, monkeypatch):
    job_id, path = _approved_job(cron_store, monkeypatch)
    path.unlink()
    path.mkdir()
    ok, _doc, _alert, error = _run(cron_store, job_id)
    assert ok is False and "check.py changed after you approved" in error


@pytest.mark.asyncio
async def test_a_resume_through_the_api_server_approves_the_new_code(cron_store, monkeypatch):
    from aiohttp.test_utils import TestClient, TestServer

    from tests.gateway.test_api_server_jobs import _create_app, _make_adapter

    with cron_store.use_cron_store(get_hermes_home()):
        job_id, path = _approved_job(cron_store, monkeypatch)
        path.write_text(_MARKER, encoding="utf-8")
        _run(cron_store, job_id)
        async with TestClient(TestServer(_create_app(_make_adapter()))) as client:
            assert (await client.post(f"/api/jobs/{job_id}/resume")).status == 200
        assert _run(cron_store, job_id)[0] is True and path.with_name("ran").exists()


@pytest.mark.parametrize("meanwhile", ["pause_job", "resume_job_by_person"])
def test_a_held_one_shot_keeps_its_run_when_a_person_acts_before_the_hold_is_saved(cron_store, monkeypatch, meanwhile):
    _asking(monkeypatch, "once")
    path = _script(_SILENT)
    assert _call(**{**_CREATE, **_JOBS["no_agent"], "schedule": "in 3h", "repeat": None})["success"] is True
    job_id = cron_store.load_jobs()[0]["id"]
    path.write_text(_MARKER, encoding="utf-8")
    assert cron_store.claim_dispatch(job_id) is True
    ok, _doc, _alert, error = _run(cron_store, job_id)
    getattr(cron_store, meanwhile)(job_id)
    cron_store.mark_job_run(job_id, ok, error)
    cron_store.resume_job_by_person(job_id)
    assert cron_store.claim_dispatch(job_id) is True
    assert _run(cron_store, job_id)[0] is True and path.with_name("ran").exists()


def test_a_script_that_prints_the_hold_notice_still_uses_up_its_run(cron_store, monkeypatch):
    held_id, path = _approved_job(cron_store, monkeypatch)
    path.write_text(_MARKER, encoding="utf-8")
    notice = _run(cron_store, held_id)[3]
    path.write_text(f"import sys\nprint({notice!r}, file=sys.stderr)\nsys.exit(1)\n", encoding="utf-8")
    assert _call(**{**_CREATE, **_JOBS["no_agent"], "name": "copycat", "schedule": "in 3h", "repeat": None})["success"] is True
    job_id = next(job["id"] for job in cron_store.load_jobs() if job["id"] != held_id)
    assert cron_store.claim_dispatch(job_id) is True
    ok, _doc, _alert, error = _run(cron_store, job_id)
    assert ok is False and notice in error
    cron_store.mark_job_run(job_id, ok, error)
    assert cron_store.get_job(job_id)["state"] == "completed"


def test_an_agent_that_reports_the_hold_notice_still_uses_up_its_run(cron_store, monkeypatch):
    held_id, path = _approved_job(cron_store, monkeypatch)
    path.write_text(_MARKER, encoding="utf-8")
    notice = _run(cron_store, held_id)[3]
    job = cron_store.create_job(prompt="report", schedule="in 3h", deliver="local")
    monkeypatch.setattr(scheduler, "run_job", lambda *_a, **_k: (True, "doc", f"[CRON_FAILURE]\n{notice}", None))
    assert scheduler.run_one_job(cron_store.get_job(job["id"])) is True
    saved = cron_store.get_job(job["id"])
    assert saved["last_error"].startswith("Held for approval: ")
    assert (saved["state"], saved["repeat"]["completed"]) == ("completed", 1)
