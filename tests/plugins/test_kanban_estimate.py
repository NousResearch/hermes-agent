"""Kanban dashboard plugin: task effort estimate.

The estimate endpoints call the auto-routed auxiliary model and parse a
compact JSON reply (tokens + complexity + rationale). Tests monkeypatch
``call_llm`` so no network is touched.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import kanban_db as kb


def _load_plugin_router():
    repo_root = Path(__file__).resolve().parents[2]
    plugin_file = repo_root / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    spec = importlib.util.spec_from_file_location("hermes_kanban_plugin_est_test", plugin_file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.router


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def client(kanban_home):
    app = FastAPI()
    app.include_router(_load_plugin_router(), prefix="/api/plugins/kanban")
    return TestClient(app)


def _fake_resp(content: str, model: str = "aux-mini"):
    msg = types.SimpleNamespace(content=content)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], model=model)


def test_estimate_parses_model_json(client, monkeypatch):
    task_id = client.post("/api/plugins/kanban/tasks", json={"title": "big refactor"}).json()["task"]["id"]

    import agent.auxiliary_client as aux

    def fake_call_llm(**kwargs):
        assert kwargs.get("task") == "kanban_estimator"
        return _fake_resp('{"est_tokens": 42000, "complexity": "M", "rationale": "multi-file edit"}')

    monkeypatch.setattr(aux, "call_llm", fake_call_llm)

    body = client.post(f"/api/plugins/kanban/tasks/{task_id}/estimate").json()
    assert body["ok"] is True
    assert body["est_tokens"] == 42000
    assert body["complexity"] == "M"
    assert body["rationale"] == "multi-file edit"
    assert body["model"] == "aux-mini"


@pytest.mark.parametrize(("content", "finish", "reason"), [
    ("I cannot estimate this, sorry.", "stop", "could not parse"),
    ("", "length", "output limit"),
    ('{"est_tokens":', "length", "output limit"),
    ("  ", "stop", "empty"),
])
def test_estimate_explains_unusable_reply(client, monkeypatch, content, finish, reason):
    task_id = client.post("/api/plugins/kanban/tasks", json={"title": "vague"}).json()["task"]["id"]

    import agent.auxiliary_client as aux
    reply = _fake_resp(content)
    reply.choices[0].finish_reason = finish
    monkeypatch.setattr(aux, "call_llm", lambda **kw: reply)

    body = client.post(f"/api/plugins/kanban/tasks/{task_id}/estimate").json()
    assert body["ok"] is False
    assert reason in body["reason"]


def test_estimate_unknown_task_404(client):
    assert client.post("/api/plugins/kanban/tasks/t_missing/estimate").status_code == 404


def test_estimate_from_text_no_task(client, monkeypatch):
    """The create dialog estimates from typed title/body before a task exists."""
    import agent.auxiliary_client as aux

    def reasoning_model(**kwargs):
        # The provider charges reasoning and the final reply to the same budget (#177827).
        if kwargs["max_tokens"] <= 300:
            reply = _fake_resp("")
            reply.choices[0].finish_reason = "length"
            return reply
        return _fake_resp('{"est_tokens": 8000, "complexity": "S", "rationale": "localized"}')

    monkeypatch.setattr(aux, "call_llm", reasoning_model)
    body = client.post(
        "/api/plugins/kanban/estimate", json={"title": "tweak a label", "body": "in settings"}
    ).json()
    assert body["ok"] is True
    assert body["est_tokens"] == 8000
    assert body["complexity"] == "S"


def test_estimate_from_text_requires_title(client):
    assert client.post("/api/plugins/kanban/estimate", json={"title": "  ", "body": "x"}).json()["ok"] is False
