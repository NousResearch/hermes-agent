from __future__ import annotations

import time

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from persistence_assembly import open_persistence, profile_scope
from tests.plugins.test_chat_import_api import CLAUDE_EXPORT, PREFIX, _load, _zip

WORK = {"profile": "work"}


@pytest.fixture
def setup(monkeypatch, _isolate_hermes_home):
    from hermes_cli import profiles
    from hermes_cli.web_server_dashboard import _plugin_route_secret_scope
    from hermes_constants import get_hermes_home

    root = get_hermes_home()
    work_home = root / "profiles" / "work"
    work_home.mkdir(parents=True)
    (work_home / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: root)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: root / "profiles")

    module = _load("dashboard/plugin_api.py", "hermes_chat_import_profiles_test")
    app = FastAPI()
    app.include_router(module.router, prefix=PREFIX, dependencies=[Depends(_plugin_route_secret_scope)])
    return TestClient(app), root, work_home


def _wait(client, job_id):
    for _ in range(200):
        job = client.get(f"{PREFIX}/jobs/{job_id}", params=WORK).json()
        if job["status"] != "importing":
            return job
        time.sleep(0.05)
    raise AssertionError("import job did not finish")


def _session(home, session_id):
    with open_persistence(profile_scope(home=home)) as store:
        return store.sessions.get(session_id)


def test_an_import_from_another_agents_settings_lands_in_that_agent_only(setup):
    client, root, work_home = setup
    data = _zip({"conversations.json": CLAUDE_EXPORT})

    preview = client.post(f"{PREFIX}/preview", params=WORK, files=[("file", ("claude.zip", data, "application/zip"))])
    started = client.post(f"{PREFIX}/import", params=WORK, json={"uploadId": preview.json()["uploadId"]})
    job = _wait(client, started.json()["jobId"])

    assert job["status"] == "completed"
    assert job["imported"] == ["conv-1", "conv-2"]
    assert _session(work_home, "conv-1").as_session_row()["title"] == "Greeting Chat"
    assert _session(work_home, "conv-2") is not None
    assert _session(root, "conv-1") is None
    assert _session(root, "conv-2") is None
