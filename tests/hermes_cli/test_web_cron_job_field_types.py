"""The jobs a client lists have each field in its documented type, whatever jobs.json holds."""

import json
import os
from pathlib import Path

import hermes_cli.web_routers.cron as routes
import hermes_cli.web_server_cron as web_cron
from hermes_cli.web_models import CronJobUpdate

ODD = {
    "enabled_toolsets": False, "workdir": False, "context_from": "b2", "deliver": ["telegram", "discord"],
    "last_error": [], "origin": "telegram", "repeat": 3, "enabled": 1, "last_failure": False, "failure_streak": "2",
}


def _store(*jobs):
    path = Path(os.environ["HERMES_HOME"]) / "cron" / "jobs.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"jobs": list(jobs)}), encoding="utf-8")
    return path


def test_a_hand_edited_job_is_listed_with_the_types_the_apps_read():
    healthy = web_cron._call_cron_for_profile("default", "create_job", prompt="p", schedule="every 1h", name="healthy",
                                              deliver="telegram", enabled_toolsets=[])
    path = _store({**healthy, "id": "odd", **ODD, "schedule": {"expr": "0 9 * * *"}}, healthy)
    before = path.read_text(encoding="utf-8-sig")

    odd, listed = routes._list_cron_jobs_sync("default")

    assert {key: odd[key] for key in ODD} == {
        "enabled_toolsets": [], "workdir": None, "context_from": ["b2"], "deliver": "telegram,discord",
        "last_error": None, "origin": None, "repeat": None, "enabled": True, "last_failure": None, "failure_streak": 0,
    }
    assert odd["schedule"] == {"expr": "0 9 * * *", "kind": "unknown"}
    # A well-formed job is sent as it is stored, an explicit zero-tool list included.
    assert {key: listed[key] for key in healthy if key in listed} == healthy
    assert path.read_text(encoding="utf-8-sig") == before


def test_an_app_that_saves_the_whole_form_does_not_give_a_no_tools_job_the_default_tools():
    """The iOS 1.0.0 editor reads the listed ``[]`` as an empty picker and sends null with every rename."""
    healthy = web_cron._call_cron_for_profile("default", "create_job", prompt="p", schedule="every 1h", name="job",
                                              deliver="local")
    for stored in (False, "web", {}, [3]):
        path = _store({**healthy, "enabled_toolsets": stored})
        [listed] = routes._list_cron_jobs_sync("default")
        assert listed["enabled_toolsets"] == []
        routes._update_cron_job_sync(
            healthy["id"], CronJobUpdate(updates={"name": "renamed", "enabled_toolsets": None}), "default")
        [job] = json.loads(path.read_text(encoding="utf-8-sig"))["jobs"]
        assert (job["name"], job["enabled_toolsets"]) == ("renamed", stored)
