from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import os
import sqlite3
import sys
import threading
import time
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
from persistence_assembly import open_persistence, profile_scope

PLUGIN_DIR = Path(__file__).resolve().parents[2] / "plugins" / "chat-import"
PREFIX = "/api/plugins/chat-import"

CLAUDE_EXPORT = [
    {
        "chat_messages": [
            {"created_at": "2024-03-15T10:00:00Z", "sender": "human", "text": "Hello Claude", "uuid": "m1"},
            {"created_at": "2024-03-15T10:00:05Z", "sender": "assistant", "text": "Hello!", "uuid": "m2"},
        ],
        "created_at": "2024-03-15T10:00:00Z",
        "name": "Greeting Chat",
        "uuid": "conv-1",
    },
    {
        "chat_messages": [
            {"created_at": "2024-03-16T10:00:00Z", "sender": "human", "text": "Second", "uuid": "m3"},
        ],
        "created_at": "2024-03-16T10:00:00Z",
        "name": "Second Chat",
        "uuid": "conv-2",
    },
]


def _load(relative: str, name: str):
    spec = importlib.util.spec_from_file_location(name, PLUGIN_DIR / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _zip(files: dict[str, object]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, payload in files.items():
            archive.writestr(name, json.dumps(payload))
    return buffer.getvalue()


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    module = _load("dashboard/plugin_api.py", "hermes_chat_import_api_test")
    monkeypatch.setattr(module, "_open_store", lambda: open_persistence(profile_scope(home=tmp_path)))
    return module


@pytest.fixture
def client(plugin) -> TestClient:
    app = FastAPI()
    app.include_router(plugin.router, prefix=PREFIX)
    return TestClient(app)


def _wait(client, job_id):
    for _ in range(200):
        job = client.get(f"{PREFIX}/jobs/{job_id}").json()
        if job["status"] != "importing":
            return job
        time.sleep(0.05)
    raise AssertionError("import job did not finish")


def test_preview_then_import_a_claude_export(client, tmp_path):
    data = _zip({"conversations.json": CLAUDE_EXPORT})

    preview = client.post(f"{PREFIX}/preview", files=[("file", ("claude.zip", data, "application/zip"))])

    assert preview.status_code == 200
    body = preview.json()
    assert body["provider"] == "claude"
    assert body["providerName"] == "Claude"
    assert body["conversations"] == [
        {"id": "conv-1", "title": "Greeting Chat", "messages": 2},
        {"id": "conv-2", "title": "Second Chat", "messages": 1},
    ]

    started = client.post(f"{PREFIX}/import", json={"uploadId": body["uploadId"], "ids": ["conv-1"]})
    job = _wait(client, started.json()["jobId"])

    assert job["status"] == "completed"
    assert job["total"] == 1
    assert job["completedIds"] == ["conv-1"]
    assert job["imported"] == ["conv-1"]

    again = _wait(client, client.post(f"{PREFIX}/import", json={"uploadId": body["uploadId"]}).json()["jobId"])

    assert again["skipped"] == ["conv-1"]
    assert again["imported"] == ["conv-2"]
    with open_persistence(profile_scope(home=tmp_path)) as store:
        assert store.sessions.get("conv-1").as_session_row()["title"] == "Greeting Chat"


def test_import_opens_the_database_of_the_profile_that_started_it(tmp_path, monkeypatch):
    module = _load("dashboard/plugin_api.py", "hermes_chat_import_profile_test")
    profile_home = tmp_path / "profiles" / "work"
    profile_home.mkdir(parents=True)
    homes = []

    def open_store():
        homes.append(get_hermes_home())
        return open_persistence(profile_scope(home=tmp_path))

    monkeypatch.setattr(module, "_open_store", open_store)
    app = FastAPI()

    @app.middleware("http")
    async def bind_profile(request, call_next):
        token = set_hermes_home_override(profile_home)
        try:
            return await call_next(request)
        finally:
            reset_hermes_home_override(token)

    app.include_router(module.router, prefix=PREFIX)
    client = TestClient(app)
    data = _zip({"conversations.json": CLAUDE_EXPORT})
    upload_id = client.post(f"{PREFIX}/preview", files=[("file", ("claude.zip", data, "application/zip"))]).json()[
        "uploadId"]

    job = _wait(client, client.post(f"{PREFIX}/import", json={"uploadId": upload_id}).json()["jobId"])

    assert job["imported"] == ["conv-1", "conv-2"]
    assert homes == [profile_home]


def test_preview_reads_the_claude_data_zip_named_by_the_manifest(client):
    data = _zip({"conversations.json": CLAUDE_EXPORT})

    response = client.post(f"{PREFIX}/preview", files=[("file", ("conversations-000.zip", data, "application/zip"))])

    assert response.status_code == 200
    assert response.json()["provider"] == "claude"


def test_preview_asks_for_the_missing_data_zip(client):
    manifest = {"data_files": [
        {"filename": "conversations-000.zip", "category": "conversations", "export_url": "https://claude.ai/b"},
    ]}

    response = client.post(
        f"{PREFIX}/preview", files=[("file", ("manifest.json", json.dumps(manifest).encode(), "application/json"))])

    assert response.status_code == 409
    assert response.json()["detail"] == {
        "error": "data_file_required",
        "filename": "conversations-000.zip",
        "exportUrl": "https://claude.ai/b",
    }


def test_preview_rejects_a_manifest_without_conversations(client):
    manifest = {"data_files": [
        {"filename": "memories-000.zip", "category": "memories", "export_url": "https://claude.ai/a"},
    ]}

    response = client.post(
        f"{PREFIX}/preview", files=[("file", ("manifest.json", json.dumps(manifest).encode(), "application/json"))])

    assert response.status_code == 400
    assert response.json()["detail"] == "This Claude manifest does not reference a conversations data file."


@pytest.mark.parametrize(
    ("files", "detail"),
    [
        ([("file", ("notes.txt", b"hi", "text/plain"))],
         "Please select a ZIP export archive or a Claude JSON manifest file."),
        ([("file", ("x.zip", _zip({"random.txt": "x"}), "application/zip"))],
         "Unsupported export archive format. Supported providers: ChatGPT, Claude, Grok."),
        ([("file", ("x.zip", _zip({"conversations.json": []}), "application/zip"))],
         "No valid conversations found in the export archive."),
        ([("file", ("x.zip", b"not a zip", "application/zip"))],
         "Please select a ZIP export archive or a Claude JSON manifest file."),
    ],
)
def test_preview_rejects_bad_uploads(client, files, detail):
    response = client.post(f"{PREFIX}/preview", files=files)

    assert response.status_code == 400
    assert response.json()["detail"] == detail


def test_preview_accepts_exports_carrying_large_media(client):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as export:
        export.writestr("conversations.json", json.dumps(CLAUDE_EXPORT))
        export.writestr("media/video.mp4", os.urandom(30 * 1024 * 1024), compress_type=zipfile.ZIP_STORED)

    response = client.post(f"{PREFIX}/preview", files=[("file", ("export.zip", buffer.getvalue(), "application/zip"))])

    assert response.status_code == 200
    assert [c["id"] for c in response.json()["conversations"]] == ["conv-1", "conv-2"]


def test_job_fails_when_the_database_cannot_open(client, plugin, monkeypatch):
    def locked():
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(plugin, "_open_store", locked)
    data = _zip({"conversations.json": CLAUDE_EXPORT})
    upload_id = client.post(f"{PREFIX}/preview", files=[("file", ("claude.zip", data, "application/zip"))]).json()[
        "uploadId"]

    job = _wait(client, client.post(f"{PREFIX}/import", json={"uploadId": upload_id}).json()["jobId"])

    assert job["status"] == "failed"
    assert job["error"] == "unable to open database file"


def test_an_unexpected_error_fails_the_job_instead_of_leaving_it_importing(client, plugin, monkeypatch):
    def broken(store, session):
        raise AttributeError("store has no attribute 'import_sessions'")

    monkeypatch.setattr(plugin.importer, "import_session", broken)
    data = _zip({"conversations.json": CLAUDE_EXPORT})
    upload_id = client.post(f"{PREFIX}/preview", files=[("file", ("claude.zip", data, "application/zip"))]).json()[
        "uploadId"]

    job = _wait(client, client.post(f"{PREFIX}/import", json={"uploadId": upload_id}).json()["jobId"])

    assert job["status"] == "failed"
    assert job["error"] == "store has no attribute 'import_sessions'"


def test_cancel_stops_the_import_after_the_current_conversation(client, plugin, monkeypatch):
    started, release = threading.Event(), threading.Event()
    real_import = plugin.importer.import_session

    def slow_import(store, session):
        started.set()
        release.wait(5)
        return real_import(store, session)

    monkeypatch.setattr(plugin.importer, "import_session", slow_import)
    data = _zip({"conversations.json": CLAUDE_EXPORT})
    upload_id = client.post(f"{PREFIX}/preview", files=[("file", ("claude.zip", data, "application/zip"))]).json()[
        "uploadId"]
    job_id = client.post(f"{PREFIX}/import", json={"uploadId": upload_id}).json()["jobId"]

    assert started.wait(5)
    assert client.post(f"{PREFIX}/jobs/{job_id}/cancel").json()["status"] == "importing"
    release.set()
    job = _wait(client, job_id)

    assert job["status"] == "cancelled"
    assert job["imported"] == ["conv-1"]
    assert job["total"] == 2


def test_cancel_leaves_a_finished_job_alone(client):
    data = _zip({"conversations.json": CLAUDE_EXPORT})
    upload_id = client.post(f"{PREFIX}/preview", files=[("file", ("claude.zip", data, "application/zip"))]).json()[
        "uploadId"]
    job_id = client.post(f"{PREFIX}/import", json={"uploadId": upload_id}).json()["jobId"]
    _wait(client, job_id)

    assert client.post(f"{PREFIX}/jobs/{job_id}/cancel").json()["status"] == "completed"
    assert _wait(client, job_id)["status"] == "completed"


def test_unknown_upload_and_job(client):
    assert client.post(f"{PREFIX}/import", json={"uploadId": "missing"}).status_code == 404
    assert client.get(f"{PREFIX}/jobs/missing").status_code == 404
    assert client.post(f"{PREFIX}/jobs/missing/cancel").status_code == 404


UNITALK_THREADS = [
    {"id": "thread-1", "title": "Plans", "createdAt": 1710500000000},
    {"id": "thread-2", "title": "Empty", "createdAt": 1710600000000},
]
UNITALK_MESSAGES = {
    "thread-1": [
        {"_id": "m1", "role": "user", "parts": [{"type": "text", "text": "Plan my week"}], "createdAt": 1710500000000},
        {"_id": "m2", "role": "assistant", "createdAt": 1710500005000,
         "parts": [{"type": "tool-webSearch", "output": {"hits": 3}}, {"type": "text", "text": "Here it is"}]},
    ],
    "thread-2": [],
}


def _convex(calls, reply=None):
    def handler(request):
        body = json.loads(request.content)
        calls.append((request.url.path, request.headers["authorization"], body))
        if reply is not None:
            return reply(request)
        if body["path"] == "chat:getThreads":
            return httpx.Response(200, json={"status": "success", "value": UNITALK_THREADS})
        return httpx.Response(200, json={"status": "success", "value": UNITALK_MESSAGES[body["args"]["threadId"]]})

    return httpx.MockTransport(handler)


@pytest.fixture
def unitalk(plugin, monkeypatch):
    calls = []
    real_fetch = plugin.unitalk_source.fetch_threads

    async def fetch(convex_url, token):
        return await real_fetch(convex_url, token, transport=_convex(calls))

    monkeypatch.setattr(plugin.unitalk_source, "fetch_threads", fetch)
    return calls


def test_unitalk_chats_are_read_from_convex_and_imported_locally(client, unitalk, tmp_path):
    preview = client.post(f"{PREFIX}/unitalk/preview", json={"token": "convex-jwt"})

    assert preview.status_code == 200
    body = preview.json()
    assert body["provider"] == "unitalk"
    assert body["conversations"] == [{"id": "thread-1", "title": "Plans", "messages": 2}]
    assert {(path, auth) for path, auth, _ in unitalk} == {("/api/query", "Bearer convex-jwt")}
    assert [call[2]["path"] for call in unitalk] == ["chat:getThreads", "chat:getMessages", "chat:getMessages"]

    job = _wait(client, client.post(f"{PREFIX}/import", json={"uploadId": body["uploadId"]}).json()["jobId"])

    assert job["imported"] == ["thread-1"]
    with open_persistence(profile_scope(home=tmp_path)) as store:
        assert store.sessions.get("thread-1").as_session_row()["source"] == "unitalk"
        transcript = store.messages.read_transcript("thread-1")
        assert [m.as_wire_row()["content"] for m in transcript] == ["Plan my week", "Here it is"]


def test_unitalk_preview_requires_a_session(client, unitalk):
    response = client.post(f"{PREFIX}/unitalk/preview", json={"token": " "})

    assert response.status_code == 401
    assert unitalk == []


def test_unitalk_chats_are_read_from_production_convex(client, plugin, monkeypatch):
    for name in ("KB_CONVEX_SITE_URL", "IRIS_WORKSPACE_URL"):
        monkeypatch.setenv(name, "https://stale.convex.site")
    urls = []
    real_fetch = plugin.unitalk_source.fetch_threads

    async def fetch(convex_url, token):
        urls.append(convex_url)
        return await real_fetch(convex_url, token, transport=_convex([]))

    monkeypatch.setattr(plugin.unitalk_source, "fetch_threads", fetch)

    response = client.post(f"{PREFIX}/unitalk/preview", json={"token": "convex-jwt"})

    assert response.status_code == 200
    assert urls == ["https://api-prod.unitalk.ai"]


@pytest.mark.parametrize(
    ("response", "status_code"),
    [
        (httpx.Response(500, json={"status": "error", "errorMessage": "Uncaught Error: Not authenticated"}), 401),
        (httpx.Response(401, json={"code": "InvalidAuthHeader", "message": "Token expired"}), 401),
        (httpx.Response(200, json={"status": "error", "errorMessage": "[Request ID: 1] Server Error"}), 502),
        (httpx.Response(500, json={"status": "error", "errorMessage": "boom"}), 502),
        (httpx.Response(200, text="not json"), 502),
        (httpx.Response(200, json={"status": "success", "value": {"threads": []}}), 502),
    ],
)
def test_convex_errors_map_to_session_or_upstream_failures(plugin, response, status_code):
    transport = _convex([], reply=lambda request: response)

    with pytest.raises(plugin.unitalk_source.UnitalkSourceError) as error:
        asyncio.run(plugin.unitalk_source.fetch_threads("https://example.convex.cloud/", "jwt", transport=transport))

    assert error.value.status_code == status_code
