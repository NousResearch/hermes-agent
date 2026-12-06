"""Contract tests for the local-engines REST routes: real FastAPI TestClient, real router, a FakeEngine
registered through the registry (no network, temp HERMES_HOME)."""

from __future__ import annotations

import threading
from contextlib import contextmanager

import hermes_yaml as yaml
import pytest
from fastapi.testclient import TestClient

from agent.local_engine import EngineBusy, EngineField, EngineForm, EngineModel, EngineUnavailable
from tests._fixtures.local_engine import FakeEngine


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    from hermes_cli import web_server
    from hermes_cli.local_runtime import catalog

    monkeypatch.setattr(catalog, "refresh_catalog_soon", lambda: None)
    test_client = TestClient(web_server.app)
    test_client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return test_client


@pytest.fixture
def run_jobs_inline(monkeypatch):
    """Job workers are real threads; record them so a test joins instead of sleeping."""
    from hermes_cli.web_routers import local_models as lm

    threads = []
    real = lm.spawn_context_thread

    def spawn(fn, *args, **kwargs):
        thread = real(fn, *args, **kwargs)
        threads.append(thread)
        return thread

    monkeypatch.setattr(lm, "spawn_context_thread", spawn)

    def finish(client, job_id):
        for thread in threads:
            thread.join(timeout=15)
        return client.get(f"/api/local-models/jobs/{job_id}").json()

    return finish


@pytest.fixture
def engine(register_local_engine):
    return register_local_engine(FakeEngine())


def _by_name(client):
    return {e["name"]: e for e in client.get("/api/local-models/engines").json()["engines"]}


def test_requires_auth():
    from hermes_cli import web_server

    assert TestClient(web_server.app).get("/api/local-models/engines").status_code == 401


def test_list_shape_with_qualified_ids(client, engine):
    entry = _by_name(client)["strata"]
    assert entry["display_name"] == "Strata"
    assert entry["availability"]["installed"] is True
    assert entry["status"]["server_running"] is True
    assert entry["models"][0]["id"] == "q" and entry["models"][0]["qualified_id"] == "strata:q"
    assert entry["can_add_models"] is False and "error" not in entry


def test_raising_list_models_marks_only_that_engine(client, register_local_engine):
    bad = register_local_engine(FakeEngine("bad"))
    bad.list_error = RuntimeError("router down")
    register_local_engine(FakeEngine("good"))

    engines = _by_name(client)
    assert engines["bad"]["error"] == "router down" and engines["bad"]["models"] == []
    assert engines["good"]["models"][0]["qualified_id"] == "good:q" and "error" not in engines["good"]
    assert "llamacpp" in engines


def test_server_action_job_calls_engine(client, engine, run_jobs_inline):
    job_id = client.post("/api/local-models/engines/strata/server", json={"action": "start"}).json()["job_id"]
    assert run_jobs_inline(client, job_id)["status"] == "done"
    job_id = client.post("/api/local-models/engines/strata/server", json={"action": "stop"}).json()["job_id"]
    assert run_jobs_inline(client, job_id)["status"] == "done"
    assert engine.actions == [("start",), ("stop",)]
    kinds = {j["kind"] for j in client.get("/api/local-models/jobs").json()["jobs"]}
    assert kinds == {"engine-action"}


def test_server_action_rejects_unknown_action(client, engine):
    assert client.post("/api/local-models/engines/strata/server", json={"action": "reboot"}).status_code == 400


def test_load_job_failure_reports_engine_message(client, engine, run_jobs_inline):
    engine.load = lambda model_id: (_ for _ in ()).throw(EngineBusy("still loading"))
    job_id = client.post("/api/local-models/engines/strata/models/q/load").json()["job_id"]
    job = run_jobs_inline(client, job_id)
    assert job["status"] == "error" and job["error"] == "still loading"


def test_load_accepts_gguf_style_and_slashed_ids(client, engine, run_jobs_inline):
    for model_id in ("Qwen3.8-27B-Q4_K_M", "org/model-v1.5"):
        job_id = client.post(f"/api/local-models/engines/strata/models/{model_id}/load").json()["job_id"]
        assert run_jobs_inline(client, job_id)["status"] == "done"
    assert engine.actions == [("load", "Qwen3.8-27B-Q4_K_M"), ("load", "org/model-v1.5")]


def test_eject_sync_and_error_statuses(client, engine):
    r = client.post("/api/local-models/engines/strata/models/q/eject")
    assert r.status_code == 200 and r.json() == {"ok": True, "message": ""}
    assert engine.ejected == ["q"]

    engine.eject_error = EngineBusy("loading q")
    r = client.post("/api/local-models/engines/strata/models/q/eject")
    assert (r.status_code, r.json()["detail"]) == (409, "loading q")

    engine.eject_error = EngineUnavailable("server stopped")
    r = client.post("/api/local-models/engines/strata/models/q/eject")
    assert (r.status_code, r.json()["detail"]) == (422, "server stopped")


def test_add_model_without_form_is_400_and_form_is_null(client, engine):
    assert client.get("/api/local-models/engines/strata/add-model-form").json() == {"form": None}
    assert client.post("/api/local-models/engines/strata/models", json={"values": {"id": "x"}}).status_code == 400


def test_add_model_with_form(client, engine):
    engine.form = EngineForm(title="Add", fields=(EngineField(key="id", label="Id", required=True),))
    assert _by_name(client)["strata"]["can_add_models"] is True
    form = client.get("/api/local-models/engines/strata/add-model-form").json()["form"]
    assert form["title"] == "Add" and form["fields"][0]["key"] == "id"

    r = client.post("/api/local-models/engines/strata/models", json={"values": {"id": "new"}})
    assert r.status_code == 200
    assert r.json()["model"]["id"] == "new" and r.json()["model"]["qualified_id"] == "strata:new"
    assert engine.added == [{"id": "new"}]


def test_add_model_value_error_is_422(client, engine):
    engine.form = EngineForm(title="Add", fields=())
    engine.add_model = lambda values: (_ for _ in ()).throw(ValueError("bad path"))
    r = client.post("/api/local-models/engines/strata/models", json={"values": {}})
    assert (r.status_code, r.json()["detail"]) == (422, "bad path")


def test_remove_model(client, engine):
    engine.remove_model = lambda model_id: f"removed {model_id}"
    r = client.delete("/api/local-models/engines/strata/models/q")
    assert r.json() == {"ok": True, "message": "removed q"}


def test_unknown_engine_is_404_everywhere(client, engine):
    base = "/api/local-models/engines/nope"
    calls = [
        client.post(f"{base}/server", json={"action": "start"}),
        client.post(f"{base}/models/q/load"),
        client.post(f"{base}/models/q/activate"),
        client.post(f"{base}/models/q/eject"),
        client.get(f"{base}/add-model-form"),
        client.post(f"{base}/models", json={"values": {}}),
        client.delete(f"{base}/models/q"),
    ]
    assert [r.status_code for r in calls] == [404] * len(calls)


def test_activate_writes_qualified_default_to_profile_config(client, engine, run_jobs_inline, tmp_path):
    # The llamacpp provider id only resolves with a staged GGUF or a reachable server; stage a stub so the
    # shared assignment machinery accepts it (the id every engine's default is persisted under).
    from hermes_cli.local_runtime.bootstrap import models_dir

    (models_dir() / "Stub.gguf").parent.mkdir(parents=True, exist_ok=True)
    (models_dir() / "Stub.gguf").write_bytes(b"GGUF" + b"\x00" * 64)
    job_id = client.post("/api/local-models/engines/strata/models/q/activate").json()["job_id"]
    assert run_jobs_inline(client, job_id)["status"] == "done"

    model = yaml.safe_load((tmp_path / ".hermes" / "config.yaml").read_text(encoding="utf-8"))["model"]
    assert model["default"] == "strata:q" and model["provider"] == "llamacpp"


def test_job_bodies_reenter_the_requested_profile_scope(client, engine, run_jobs_inline, monkeypatch):
    """Worker threads do not inherit the request's scope: the engine must be looked up inside a scope
    the body entered itself. Thread-local (not a contextvar) so only an in-thread entry counts."""
    from hermes_cli.web_routers import local_engines as le

    active = threading.local()
    seen = []

    @contextmanager
    def scope(profile):
        previous = getattr(active, "profile", None)
        active.profile = profile
        try:
            yield
        finally:
            active.profile = previous

    real_get = le.get_engine

    def get_engine(name):
        seen.append((threading.current_thread() is threading.main_thread(), getattr(active, "profile", None)))
        return real_get(name)

    monkeypatch.setattr(le, "_config_profile_scope", scope)
    monkeypatch.setattr(le, "get_engine", get_engine)

    job_id = client.post("/api/local-models/engines/strata/models/q/load?profile=work").json()["job_id"]
    assert run_jobs_inline(client, job_id)["status"] == "done"

    assert seen and all(profile == "work" for _, profile in seen), seen
    assert any(not on_request_thread for on_request_thread, _ in seen), "worker thread never looked up the engine"
