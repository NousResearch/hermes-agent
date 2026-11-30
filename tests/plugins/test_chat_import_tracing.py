from __future__ import annotations

import importlib.util
import io
import json
import logging
import sqlite3
import sys
import time
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_state import SessionDB

PLUGIN_DIR = Path(__file__).resolve().parents[2] / "plugins" / "chat-import"
PREFIX = "/api/plugins/chat-import"
LOGGER = "plugins.chat_import"
SESSION_TOKEN = "unitalk-session-secret"

CLAUDE_EXPORT = [
    {
        "chat_messages": [
            {"created_at": "2024-03-15T10:00:00Z", "sender": "human", "text": "Hello", "uuid": "m1"},
        ],
        "created_at": "2024-03-15T10:00:00Z",
        "name": "First",
        "uuid": "conv-1",
    },
    {
        "chat_messages": [
            {"created_at": "2024-03-16T10:00:00Z", "sender": "human", "text": "Again", "uuid": "m2"},
        ],
        "created_at": "2024-03-16T10:00:00Z",
        "name": "Second",
        "uuid": "conv-2",
    },
]


def _zip(files: dict[str, object]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, payload in files.items():
            archive.writestr(name, json.dumps(payload))
    return buffer.getvalue()


def _events(caplog, level=logging.WARNING) -> list[dict]:
    return [
        json.loads(record.getMessage().removeprefix("chat_import.error "))
        for record in caplog.records
        if record.name == LOGGER and record.levelno == level and record.getMessage().startswith("chat_import.error ")
    ]


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("hermes_chat_import_tracing_test", PLUGIN_DIR / "dashboard" / "plugin_api.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_open_db", lambda: SessionDB(db_path=tmp_path / "state.db"))
    return module


@pytest.fixture
def client(plugin) -> TestClient:
    app = FastAPI()
    app.include_router(plugin.router, prefix=PREFIX)
    return TestClient(app)


def _preview(client) -> str:
    data = _zip({"conversations.json": CLAUDE_EXPORT})
    return client.post(f"{PREFIX}/preview", files=[("file", ("claude.zip", data, "application/zip"))]).json()["uploadId"]


def _import(client, upload_id: str) -> tuple[str, dict]:
    response = client.post(f"{PREFIX}/import", json={"uploadId": upload_id})
    job_id = response.json()["jobId"]
    for _ in range(200):
        job = client.get(f"{PREFIX}/jobs/{job_id}").json()
        if job["status"] != "importing":
            return job_id, job
        time.sleep(0.05)
    raise AssertionError("import job did not finish")


def test_a_bad_archive_returns_the_step_and_logs_it_below_warning(client, caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        response = client.post(f"{PREFIX}/preview", files=[("file", ("x.zip", b"not a zip", "application/zip"))])

    body = response.json()
    assert response.status_code == 400
    assert body["step"] == "archive_read" and body["requestId"].startswith("hermes_")
    assert _events(caplog) == []
    [event] = _events(caplog, logging.INFO)
    assert event["route"] == f"POST {PREFIX}/preview" and event["status"] == 400
    assert event["step"] == "archive_read" and event["requestId"] == body["requestId"]


def test_a_missing_data_zip_keeps_its_detail_and_adds_the_step(client):
    manifest = {"data_files": [
        {"filename": "conversations-000.zip", "category": "conversations", "export_url": "https://claude.ai/b"},
    ]}
    response = client.post(
        f"{PREFIX}/preview", files=[("file", ("manifest.json", json.dumps(manifest).encode(), "application/json"))])

    body = response.json()
    assert response.status_code == 409
    assert body["detail"]["error"] == "data_file_required"
    assert body["step"] == "manifest_read"


def test_a_database_failure_is_logged_with_the_job_and_the_import_request_id(client, plugin, monkeypatch, caplog):
    def locked():
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(plugin, "_open_db", locked)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        job_id, job = _import(client, _preview(client))

    assert job["status"] == "failed" and job["step"] == "session_db"
    assert job["requestId"].startswith("hermes_")
    [event] = _events(caplog)
    assert event["step"] == "session_db" and event["jobId"] == job_id
    assert event["requestId"] == job["requestId"]
    assert event["message"] == "OperationalError: unable to open database file"


def test_failed_conversations_are_summarised_in_one_warning(client, plugin, monkeypatch, caplog):
    real_import = plugin.importer.import_session

    def refuse_second(db, session):
        if session["id"] == "conv-2":
            raise ValueError("refused")
        return real_import(db, session)

    monkeypatch.setattr(plugin.importer, "import_session", refuse_second)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        job_id, job = _import(client, _preview(client))

    assert job["status"] == "completed" and job["failed"] == {"conv-2": "refused"}
    [event] = _events(caplog)
    assert event["step"] == "session_import" and event["jobId"] == job_id
    assert event["failed"] == 1 and event["total"] == 2
    assert event["conversationIds"] == ["conv-2"] and event["message"] == "refused"


def test_a_convex_failure_is_tagged_convex_request_without_the_session_token(client, plugin, monkeypatch, caplog):
    def failing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"status": "error", "errorMessage": "Server Error"})

    real_fetch = plugin.unitalk_source.fetch_threads

    async def fetch(convex_url, token):
        return await real_fetch(convex_url, token, transport=httpx.MockTransport(failing))

    monkeypatch.setattr(plugin, "_convex_url", lambda: "https://example.convex.cloud")
    monkeypatch.setattr(plugin.unitalk_source, "fetch_threads", fetch)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        response = client.post(f"{PREFIX}/unitalk/preview", json={"token": SESSION_TOKEN})

    body = response.json()
    assert response.status_code == 502
    assert body == {
        "detail": "Unitalk chats could not be read",
        "step": "convex_request",
        "service": "convex",
        "requestId": body["requestId"],
    }
    [event] = _events(caplog)
    assert event["route"] == f"POST {PREFIX}/unitalk/preview" and event["requestId"] == body["requestId"]
    assert event["message"] == "Unitalk chats could not be read: chat:getThreads status 500: Server Error"
    assert SESSION_TOKEN not in caplog.text


def test_a_missing_unitalk_session_is_a_warning(client, caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        response = client.post(f"{PREFIX}/unitalk/preview", json={})

    assert response.status_code == 401 and response.json()["step"] == "unitalk_session"
    [event] = _events(caplog)
    assert event["step"] == "unitalk_session" and event["status"] == 401
