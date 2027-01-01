"""Integration tests for API-server attachments: Chat, Responses and session chat,
plus the /v1/files store routes. Stub pattern follows
``test_api_server_input_audio.py``: real handlers, patched ``_run_agent``."""

import asyncio
import base64
import json
import os
import threading
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter, _session_chat_user_message_async
from gateway.platforms.api_server_files_store import FilesStore


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def _app(adapter):
    app = web.Application()
    app["api_server_adapter"] = adapter
    app.router.add_post("/v1/chat/completions", adapter._handle_chat_completions)
    app.router.add_post("/v1/responses", adapter._handle_responses)
    return app


async def _post(path, body):
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    captured = {}

    async def _stub(**kwargs):
        captured.update(kwargs)
        return {"final_response": "ok", "messages": [], "api_calls": 1}, {
            "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_run_agent", new=MagicMock(side_effect=_stub)):
            resp = await cli.post(path, json=body)
            return resp.status, await resp.json(), captured


def _cap(monkeypatch, limit=10):
    # api_server_attachments resolves its own imported name; base resolves
    # validate_inbound_media_size's. Patch both so either lookup sees the cap.
    monkeypatch.setattr(
        "gateway.platforms.api_server_attachments.get_inbound_media_max_bytes", lambda: limit)
    monkeypatch.setattr(
        "gateway.platforms.base.get_inbound_media_max_bytes", lambda: limit)


@pytest.mark.asyncio
async def test_chat_file_part_base64_txt_inlines_content():
    status, _, captured = await _post("/v1/chat/completions", {
        "model": "hermes-agent",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is this?"},
            {"type": "file", "file": {"file_data": _b64(b"hello note"), "filename": "note.txt"}}]}]})
    assert status == 200
    assert "[Content of note.txt]:" in repr(captured["user_message"])
    assert "hello note" in repr(captured["user_message"])


@pytest.mark.asyncio
async def test_chat_file_part_unknown_file_id_is_404():
    status, err, captured = await _post("/v1/chat/completions", {
        "model": "hermes-agent",
        "messages": [{"role": "user", "content": [
            {"type": "file", "file": {"file_id": "file_does_not_exist_xyz", "filename": "note.txt"}}]}]})
    assert status == 404
    assert err["error"]["code"] == "file_not_found"
    assert not captured


@pytest.mark.asyncio
async def test_chat_file_part_seeded_file_id_inlines(tmp_path, monkeypatch):
    # Seed under an explicit HERMES_HOME (conftest isolates it per test); the
    # handler's FilesStore() resolves the same env var at request time.
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "seeded-home"))
    record = FilesStore().upload(b"seeded note body", "note.txt", "text/plain")
    status, _, captured = await _post("/v1/chat/completions", {
        "model": "hermes-agent",
        "messages": [{"role": "user", "content": [
            {"type": "file", "file": {"file_id": record["id"]}}]}]})
    assert status == 200
    assert "[Content of note.txt]:" in repr(captured["user_message"])
    assert "seeded note body" in repr(captured["user_message"])


@pytest.mark.asyncio
async def test_chat_system_file_part_is_400_invalid_content_part():
    status, err, captured = await _post("/v1/chat/completions", {
        "model": "hermes-agent",
        "messages": [
            {"role": "system", "content": [
                {"type": "file", "file": {"file_data": _b64(b"hello"), "filename": "note.txt"}}]},
            {"role": "user", "content": "hi"}]})
    assert status == 400
    assert err["error"]["code"] == "invalid_content_part"
    assert not captured


@pytest.mark.asyncio
async def test_responses_input_file_http_url_is_400_invalid_file_url():
    status, err, captured = await _post("/v1/responses", {
        "model": "hermes-agent",
        "input": [{"role": "user", "content": [
            {"type": "input_file", "file_url": "http://example.com/a.pdf", "filename": "a.pdf"}]}]})
    assert status == 400
    assert err["error"]["code"] == "invalid_file_url"
    assert not captured


@pytest.mark.asyncio
async def test_responses_input_file_oversized_base64_is_400(monkeypatch):
    _cap(monkeypatch, limit=10)
    status, err, captured = await _post("/v1/responses", {
        "model": "hermes-agent",
        "input": [{"role": "user", "content": [
            {"type": "input_file", "file_data": _b64(b"0123456789abcdefghij"),
             "filename": "note.txt"}]}]})
    assert status == 400
    assert err["error"]["type"] == "invalid_request_error"
    assert err["error"]["code"] == "file_too_large"
    assert not captured


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [True, False])
async def test_prepare_session_chat_audio_requires_native_model(native):
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    audio = {"type": "input_audio", "input_audio": {"data": _b64(b"RIFF"), "format": "wav"}}
    request = MagicMock(headers={}, match_info={"session_id": "session-audio"},
                        json=AsyncMock(return_value={"message": [audio]}))
    with patch.object(adapter, "_get_existing_session_or_404", return_value=({}, None)), \
            patch("gateway.platforms.api_server_media_parts.audio_input_native", return_value=native) as gate:
        ctx, err = await adapter._prepare_session_chat(request)
    assert gate.call_args.kwargs["session_key"] == "session-audio"
    if native:
        assert err is None and ctx["run_kwargs"]["user_message"] == [audio]
    else:
        assert ctx is None and err.status == 400 and "unsupported_content_type" in err.text


@pytest.mark.asyncio
async def test_session_chat_duplicate_files_cached_once():
    part = {"type": "file", "file": {"file_data": _b64(b"hello"), "filename": "note.txt"}}
    with patch("gateway.platforms.api_server_attachments.cache_media_bytes_async", return_value="/cache/note.txt") as cache:
        content, err = await _session_chat_user_message_async({"message": [part, part]})
    assert err is None and len(content) == 2
    cache.assert_awaited_once()


def test_responses_history_omits_only_inline_images():
    import hashlib
    from session_rules.api_payloads import RETAINED, history_without_audio

    keep = [{"type": "text", "text": "caption"}, {"type": "image_url", "image_url": {"url": "https://example.com/a"}}]
    parts = [*keep, {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}}]
    history = history_without_audio([{"content": parts, "api_content": parts}])
    retained = {"type": "image_url", "image_url": {"url": RETAINED + hashlib.sha256(b"a").hexdigest()}}
    expected = [*keep, retained]
    assert history == [{"content": expected, "api_content": expected}]
    assert "data:" not in repr(history) and "data:" in repr(parts)


@pytest.mark.asyncio
async def test_session_chat_async_inlines_base64_txt():
    content, err = await _session_chat_user_message_async({"message": [
        {"type": "file", "file": {"file_data": _b64(b"hello session"), "filename": "note.txt"}}]})
    assert err is None
    assert "[Content of note.txt]:" in repr(content)
    assert "hello session" in repr(content)


@pytest.mark.asyncio
async def test_session_chat_async_seeded_file_id_inlines(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "seeded-home"))
    record = FilesStore().upload(b"seeded note body", "note.txt", "text/plain")
    content, err = await _session_chat_user_message_async({"message": [
        {"type": "file", "file": {"file_id": record["id"]}}]})
    assert err is None
    assert "[Content of note.txt]:" in repr(content)
    assert "seeded note body" in repr(content)


# file_id matrix: seeded resolves, unknown and cross-profile are the same 404.
_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")


def _seed_file_id(tmp_path, monkeypatch, home, *, data=b"seeded note body",
                  filename="note.txt", mime_type="text/plain"):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / home))
    return FilesStore().upload(data, filename, mime_type)["id"]


def _chat_file_id_body(file_id):
    return {"model": "hermes-agent", "messages": [{"role": "user", "content": [
        {"type": "file", "file": {"file_id": file_id}}]}]}


def _responses_file_id_body(file_id, *, kind="input_file"):
    return {"model": "hermes-agent", "input": [{"role": "user", "content": [
        {"type": kind, "file_id": file_id}]}]}


def _session_file_id_body(file_id, *, kind="file"):
    part = ({"type": "file", "file": {"file_id": file_id}} if kind == "file"
            else {"type": kind, "file_id": file_id})
    return {"message": [part]}


async def _request_file_id(route, file_id, *, kind=None):
    """-> (status, error payload or response json, captured kwargs/content)."""
    if route == "chat":
        return await _post("/v1/chat/completions", _chat_file_id_body(file_id))
    if route == "responses":
        return await _post("/v1/responses", _responses_file_id_body(file_id, kind=kind or "input_file"))
    content, err = await _session_chat_user_message_async(
        _session_file_id_body(file_id, kind=kind or "file"))
    if err is None:
        return 200, None, content
    return err.status, json.loads(err.text), None


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["chat", "responses"])
async def test_file_id_seeded_resolves_http_routes(route, tmp_path, monkeypatch):
    file_id = _seed_file_id(tmp_path, monkeypatch, "seeded-home")
    status, _, captured = await _request_file_id(route, file_id)
    assert status == 200
    assert "[Content of note.txt]:" in repr(captured)
    assert "seeded note body" in repr(captured)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["responses", "session"])
async def test_file_id_seeded_input_file_resolves(route, tmp_path, monkeypatch):
    file_id = _seed_file_id(tmp_path, monkeypatch, "seeded-home")
    status, _, captured = await _request_file_id(route, file_id, kind="input_file")
    assert status == 200
    assert "[Content of note.txt]:" in repr(captured)
    assert "seeded note body" in repr(captured)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["responses", "session"])
async def test_file_id_seeded_input_image_resolves(route, tmp_path, monkeypatch):
    file_id = _seed_file_id(tmp_path, monkeypatch, "seeded-home", data=_PNG_1X1,
                            filename="pic.png", mime_type="image/png")
    status, _, captured = await _request_file_id(route, file_id, kind="input_image")
    assert status == 200
    assert "data:image/png;base64," in repr(captured)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["chat", "responses", "session"])
async def test_file_id_unknown_and_cross_profile_are_identical_404(route, tmp_path, monkeypatch):
    cross_id = _seed_file_id(tmp_path, monkeypatch, "other-home")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "requester-home"))
    unknown_id = "file_unknown_does_not_exist_xyz"
    u_status, u_payload, u_captured = await _request_file_id(route, unknown_id)
    c_status, c_payload, c_captured = await _request_file_id(route, cross_id)
    assert u_status == 404 and c_status == 404
    assert u_payload == c_payload
    assert u_payload["error"]["code"] == "file_not_found"
    assert u_payload["error"]["message"] == "Referenced file was not found in this profile."
    assert unknown_id not in u_payload["error"]["message"]
    assert cross_id not in c_payload["error"]["message"]
    assert not u_captured and not c_captured


def _files_app(adapter):
    app = web.Application()
    app["api_server_adapter"] = adapter
    for method, path, handler in adapter._http_route_table():
        if path == "/v1/files" or path.startswith("/v1/files/"):
            getattr(app.router, f"add_{method.lower()}")(path, handler)
    return app


@pytest.mark.asyncio
async def test_files_upload_list_content_delete_then_404():
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    async with TestClient(TestServer(_files_app(adapter))) as cli:
        resp = await cli.post("/v1/files?filename=note.txt", data=b"hello files",
                              headers={"Content-Type": "text/plain"})
        assert resp.status == 200
        record = await resp.json()
        file_id = record["id"]
        assert record["filename"] == "note.txt"

        resp = await cli.get("/v1/files")
        assert resp.status == 200
        assert any(entry["id"] == file_id for entry in (await resp.json())["data"])

        resp = await cli.get(f"/v1/files/{file_id}/content")
        assert resp.status == 200
        assert await resp.read() == b"hello files"

        resp = await cli.delete(f"/v1/files/{file_id}")
        assert resp.status == 200
        assert await resp.json() == {"deleted": True}

        resp = await cli.get(f"/v1/files/{file_id}")
        assert resp.status == 404
        assert (await resp.json())["error"]["code"] == "file_not_found"


@pytest.mark.asyncio
async def test_files_file_object_shape_upload_list_and_get_by_id():
    payload = b"hello file object"
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    async with TestClient(TestServer(_files_app(adapter))) as cli:
        resp = await cli.post("/v1/files?filename=note.txt", data=payload,
                              headers={"Content-Type": "text/plain"})
        assert resp.status == 200
        uploaded_text = await resp.text()
        uploaded = json.loads(uploaded_text)
        file_id = uploaded["id"]
        assert uploaded == {
            "id": file_id,
            "object": "file",
            "bytes": len(payload),
            "filename": "note.txt",
            "purpose": "assistants",
            "created_at": uploaded["created_at"],
            "status": "processed",
        }
        assert isinstance(uploaded["created_at"], int)
        assert "sha256" not in uploaded_text

        resp = await cli.get("/v1/files")
        assert resp.status == 200
        listed_text = await resp.text()
        entries = json.loads(listed_text)["data"]
        assert any(entry["id"] == file_id for entry in entries)
        listed = next(entry for entry in entries if entry["id"] == file_id)
        assert listed["object"] == "file"
        assert listed["bytes"] == len(payload)
        assert listed["filename"] == "note.txt"
        assert listed["purpose"] == "assistants"
        assert isinstance(listed["created_at"], int)
        assert listed["status"] == "processed"
        assert "sha256" not in listed_text

        resp = await cli.get(f"/v1/files/{file_id}")
        assert resp.status == 200
        fetched_text = await resp.text()
        fetched = json.loads(fetched_text)
        assert fetched == listed
        assert "sha256" not in fetched_text


def test_file_object_uses_record_purpose_and_epoch_created_at():
    from gateway.platforms.api_server_files_routes import _file_object

    obj = _file_object({
        "id": "file_abc", "filename": "a.txt", "mime_type": "text/plain",
        "size": 3, "sha256": "deadbeef",
        "created_at": "2026-12-31T12:00:00+00:00", "purpose": "vision",
    })
    assert obj == {
        "id": "file_abc", "object": "file", "bytes": 3, "filename": "a.txt",
        "purpose": "vision", "created_at": 1798718400, "status": "processed",
    }


@pytest.mark.asyncio
async def test_files_upload_corrupt_index_is_storage_error():
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    async with TestClient(TestServer(_files_app(adapter))) as cli:
        with patch.object(FilesStore, "upload_file", side_effect=ValueError("corrupt index")):
            resp = await cli.post("/v1/files", data=b"hello")
        assert resp.status == 500
        assert (await resp.json())["error"]["code"] == "storage_error"


@pytest.mark.asyncio
async def test_files_oversized_upload_is_400(monkeypatch):
    _cap(monkeypatch, limit=10)
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    async with TestClient(TestServer(_files_app(adapter))) as cli:
        resp = await cli.post("/v1/files?filename=big.txt", data=b"12345678901234567890",
                              headers={"Content-Type": "text/plain"})
        assert resp.status == 400
        assert (await resp.json())["error"]["code"] == "file_too_large"


def _store_root(home):
    from pathlib import Path
    return Path(home) / "files"


def _assert_no_spool_leftovers(root):
    if not root.exists():
        return
    assert [p for p in root.iterdir() if p.name.startswith(".upload.") or p.name.endswith(".tmp")] == []


@pytest.mark.asyncio
async def test_files_upload_spools_and_persists_valid_upload(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    async with TestClient(TestServer(_files_app(adapter))) as cli:
        resp = await cli.post("/v1/files?filename=note.txt", data=b"hello spool",
                              headers={"Content-Type": "text/plain"})
        assert resp.status == 200
        record = await resp.json()
        assert record["filename"] == "note.txt"
        assert record["bytes"] == len(b"hello spool")
        resp = await cli.get(f"/v1/files/{record['id']}/content")
        assert resp.status == 200
        assert await resp.read() == b"hello spool"
    root = _store_root(home)
    assert sorted(p.name for p in root.iterdir()) == sorted([record["id"], "index.json"])
    _assert_no_spool_leftovers(root)


@pytest.mark.asyncio
async def test_files_upload_spool_oversized_media_is_400_no_leftover(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _cap(monkeypatch, limit=10)
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    async with TestClient(TestServer(_files_app(adapter))) as cli:
        resp = await cli.post("/v1/files?filename=big.txt", data=b"12345678901234567890",
                              headers={"Content-Type": "text/plain"})
        assert resp.status == 400
        assert (await resp.json())["error"]["code"] == "file_too_large"
    root = _store_root(home)
    assert root.is_dir()
    assert list(root.iterdir()) == []
    _assert_no_spool_leftovers(root)


@pytest.mark.asyncio
async def test_files_upload_spool_oversized_body_is_413_no_leftover(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _cap(monkeypatch, limit=10_000_000)
    monkeypatch.setattr(
        "gateway.platforms.api_server_attachments.request_body_max_bytes", lambda: 10)
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    async with TestClient(TestServer(_files_app(adapter))) as cli:
        resp = await cli.post("/v1/files?filename=big.txt", data=b"12345678901234567890",
                              headers={"Content-Type": "text/plain"})
        assert resp.status == 413
        assert (await resp.json())["error"]["code"] == "body_too_large"
    root = _store_root(home)
    assert root.is_dir()
    assert list(root.iterdir()) == []
    _assert_no_spool_leftovers(root)


class _FakeStream:
    def __init__(self, chunks, error=None):
        self._chunks = chunks
        self._error = error

    def iter_chunked(self, _size):
        chunks, error = self._chunks, self._error

        async def _gen():
            for chunk in chunks:
                yield chunk
            if error is not None:
                raise error

        return _gen()


class _FakeUploadRequest:
    def __init__(self, stream, filename="early.txt"):
        self.query = {"filename": filename}
        self.headers = {"Content-Type": "text/plain"}
        self.content = stream


@pytest.mark.asyncio
async def test_files_upload_spool_early_stream_termination_cleans_up(tmp_path, monkeypatch):
    from gateway.platforms.api_server_files_routes import _handle_upload_file

    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    request = _FakeUploadRequest(
        _FakeStream([b"first chunk"], error=ConnectionResetError("client gone")))
    resp = await _handle_upload_file(None, request)
    assert resp.status == 500
    assert json.loads(resp.text)["error"]["code"] == "storage_error"
    root = _store_root(home)
    assert root.is_dir()
    assert list(root.iterdir()) == []
    _assert_no_spool_leftovers(root)


@pytest.mark.asyncio
async def test_files_upload_spool_unlimited_mode_succeeds(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _cap(monkeypatch, limit=0)
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    payload = b"unlimited " * 100
    async with TestClient(TestServer(_files_app(adapter))) as cli:
        resp = await cli.post("/v1/files?filename=big.bin", data=payload,
                              headers={"Content-Type": "application/octet-stream"})
        assert resp.status == 200
        record = await resp.json()
        assert record["bytes"] == len(payload)
        resp = await cli.get(f"/v1/files/{record['id']}/content")
        assert await resp.read() == payload
    _assert_no_spool_leftovers(_store_root(home))


class _ObservedQueue(asyncio.Queue):
    """``asyncio.Queue`` that records when a producer waits for space."""

    def __init__(self, maxsize):
        super().__init__(maxsize=maxsize)
        self.blocked = asyncio.Event()

    async def put(self, item):
        if self.full():
            self.blocked.set()
        await super().put(item)


@pytest.mark.asyncio
async def test_feed_upload_chunks_backpressures_on_bounded_queue():
    from gateway.platforms.api_server_files_routes import _SPOOL_DONE, _feed_upload_chunks

    chunks = [b"a", b"b", b"c"]
    queue = _ObservedQueue(maxsize=1)
    task = asyncio.create_task(_feed_upload_chunks(_FakeUploadRequest(_FakeStream(chunks)), queue))
    blocked_wait = asyncio.create_task(queue.blocked.wait())
    try:
        done, _ = await asyncio.wait(
            {blocked_wait, task}, timeout=5, return_when=asyncio.FIRST_COMPLETED)
        assert blocked_wait in done, "producer never blocked on the full queue"
        assert not task.done()
        received = []
        while True:
            item = await asyncio.wait_for(queue.get(), timeout=5)
            if item is _SPOOL_DONE:
                break
            received.append(item)
        await asyncio.wait_for(task, timeout=5)
        assert received == chunks
    finally:
        for pending in (blocked_wait, task):
            if not pending.done():
                pending.cancel()
        await asyncio.gather(blocked_wait, task, return_exceptions=True)


@pytest.mark.asyncio
async def test_files_upload_spool_runs_off_loop_with_bounded_queue(tmp_path, monkeypatch):
    from gateway.platforms import api_server_files_routes as routes

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    worker_started = asyncio.Event()
    release_worker = threading.Event()
    captured = {}

    def gated_spool(chunks, **kwargs):
        captured["thread"] = threading.get_ident()
        captured["queue"] = chunks
        loop.call_soon_threadsafe(worker_started.set)
        release_worker.wait(timeout=5)
        raise RuntimeError("gated worker")

    monkeypatch.setattr(routes, "_spool_upload", gated_spool)
    request = _FakeUploadRequest(_FakeStream([b"chunk"] * 10))
    task = asyncio.create_task(routes._handle_upload_file(None, request))
    try:
        await asyncio.wait_for(worker_started.wait(), timeout=5)
    finally:
        release_worker.set()
    resp = await asyncio.wait_for(task, timeout=5)
    assert resp.status == 500
    assert captured["thread"] != loop_thread
    assert isinstance(captured["queue"], asyncio.Queue)
    assert 0 < captured["queue"].maxsize <= 16


@pytest.mark.asyncio
async def test_files_upload_rejects_oversized_chunk_before_writing(tmp_path, monkeypatch):
    from gateway.platforms import api_server_files_routes as routes

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    _cap(monkeypatch, limit=10)
    writes = []
    real_fdopen = os.fdopen

    class _WriteSpy:
        def __init__(self, handle):
            self._handle = handle

        def write(self, data):
            writes.append(bytes(data))
            return self._handle.write(data)

        def __enter__(self):
            self._handle.__enter__()
            return self

        def __exit__(self, *exc):
            return self._handle.__exit__(*exc)

    monkeypatch.setattr(
        routes, "os", types.SimpleNamespace(fdopen=lambda fd, mode: _WriteSpy(real_fdopen(fd, mode))))
    resp = await routes._handle_upload_file(
        None, _FakeUploadRequest(_FakeStream([b"12345", b"678901"])))
    assert resp.status == 400
    assert json.loads(resp.text)["error"]["code"] == "file_too_large"
    assert writes == [b"12345"]
    assert list(_store_root(tmp_path / "home").iterdir()) == []


@pytest.mark.asyncio
async def test_files_upload_hash_init_failure_leaves_no_temp_file(tmp_path, monkeypatch):
    from gateway.platforms import api_server_files_routes as routes

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))

    def fail_hash():
        raise RuntimeError("hash unavailable")

    monkeypatch.setattr(routes, "hashlib", types.SimpleNamespace(sha256=fail_hash))
    resp = await routes._handle_upload_file(None, _FakeUploadRequest(_FakeStream([b"data"])))
    assert resp.status == 500
    assert json.loads(resp.text)["error"]["code"] == "storage_error"
    root = _store_root(tmp_path / "home")
    assert not root.exists() or list(root.iterdir()) == []


@pytest.mark.asyncio
async def test_files_upload_cancel_mid_stream_cleans_up_spool(tmp_path, monkeypatch):
    from gateway.platforms import api_server_files_routes as routes

    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    loop = asyncio.get_running_loop()
    release = asyncio.Event()
    written = asyncio.Event()
    real_fdopen = os.fdopen
    loop_thread = threading.get_ident()
    deleting = asyncio.Event()
    allow_delete = threading.Event()
    worker_done = threading.Event()
    deletions = []
    real_unlink = routes.Path.unlink
    real_spool = routes._spool_upload

    def gated_unlink(path, **kwargs):
        if path.name.startswith(".upload."):
            deletions.append(threading.get_ident())
            loop.call_soon_threadsafe(deleting.set)
            allow_delete.wait(timeout=10)
        return real_unlink(path, **kwargs)

    def tracking_spool(*args, **kwargs):
        try:
            return real_spool(*args, **kwargs)
        finally:
            worker_done.set()

    monkeypatch.setattr(routes.Path, "unlink", gated_unlink)
    monkeypatch.setattr(routes, "_spool_upload", tracking_spool)

    class _WriteSignal:
        def __init__(self, handle):
            self._handle = handle

        def write(self, data):
            result = self._handle.write(data)
            loop.call_soon_threadsafe(written.set)
            return result

        def __enter__(self):
            self._handle.__enter__()
            return self

        def __exit__(self, *exc):
            return self._handle.__exit__(*exc)

    monkeypatch.setattr(
        routes, "os", types.SimpleNamespace(fdopen=lambda fd, mode: _WriteSignal(real_fdopen(fd, mode))))

    producer_tasks = []
    original_feed = routes._feed_upload_chunks

    async def tracking_feed(request, chunks):
        producer_tasks.append(asyncio.current_task())
        await original_feed(request, chunks)

    monkeypatch.setattr(routes, "_feed_upload_chunks", tracking_feed)

    class _GatedStream:
        def iter_chunked(self, _size):
            async def _gen():
                yield b"partial"
                await release.wait()
                yield b"tail"

            return _gen()

    task = asyncio.create_task(routes._handle_upload_file(None, _FakeUploadRequest(_GatedStream())))
    try:
        await asyncio.wait_for(written.wait(), timeout=5)
        task.cancel()
        await asyncio.wait_for(deleting.wait(), timeout=5)
        assert producer_tasks and all(t.done() for t in producer_tasks)
        assert deletions and loop_thread not in deletions
        task.cancel()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not task.done(), "second cancellation abandoned the spool thread"
        allow_delete.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        assert worker_done.is_set()
        _assert_no_spool_leftovers(_store_root(home))
    finally:
        allow_delete.set()
        release.set()
        await asyncio.gather(task, *producer_tasks, return_exceptions=True)
        if deleting.is_set():
            assert await asyncio.to_thread(worker_done.wait, 5)


@pytest.mark.asyncio
async def test_files_upload_cancel_during_storage_joins_before_unlink(tmp_path, monkeypatch):
    from gateway.platforms import api_server_files_routes as routes

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    events = []
    real_unlink = routes.Path.unlink

    def gated_storage(self, path, *args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        release.wait(timeout=10)
        events.append(("storage", path.exists()))
        finished.set()
        raise ValueError("storage failed")

    def tracking_unlink(path, **kwargs):
        if path.name.startswith(".upload."):
            events.append(("unlink", threading.get_ident()))
        return real_unlink(path, **kwargs)

    monkeypatch.setattr(FilesStore, "upload_file", gated_storage)
    monkeypatch.setattr(routes.Path, "unlink", tracking_unlink)
    request = _FakeUploadRequest(_FakeStream([b"data"]))
    task = asyncio.create_task(routes._handle_upload_file(None, request))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        assert not events
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        assert finished.is_set()
        assert events[0] == ("storage", True)
        assert events[1][0] == "unlink" and events[1][1] != threading.get_ident()
        _assert_no_spool_leftovers(_store_root(tmp_path))
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        if started.is_set():
            assert await asyncio.to_thread(finished.wait, 5)


def _write_corrupt_index(home, payload: str):
    from pathlib import Path

    root = Path(home) / "files"
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.json").write_text(payload, encoding="utf-8")


@pytest.mark.parametrize("payload", [
    pytest.param("{not json", id="invalid_json"),
    pytest.param(json.dumps([{
        "id": "file_corrupt", "filename": "a.txt", "size": 3,
        "created_at": "2026-12-31T12:00:00+00:00"}]), id="missing_mime_type"),
    pytest.param(json.dumps([{
        "id": "file_corrupt", "filename": "a.txt", "mime_type": "text/plain",
        "size": 3, "created_at": "not-a-date"}]), id="unparseable_created_at"),
    pytest.param(json.dumps([{
        "id": "", "filename": "a.txt", "mime_type": "text/plain",
        "size": 3, "created_at": "2026-12-31T12:00:00+00:00"}]), id="empty_id"),
    pytest.param(json.dumps([{
        "id": "file_corrupt", "filename": "a.txt", "mime_type": "text/plain",
        "size": -1, "created_at": "2026-12-31T12:00:00+00:00"}]), id="negative_size"),
    pytest.param("[" * 100_000 + "]" * 100_000, id="deeply_nested"),
])
@pytest.mark.asyncio
async def test_files_corrupt_index_is_storage_error_envelope(tmp_path, monkeypatch, payload):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_corrupt_index(tmp_path, payload)
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    async with TestClient(TestServer(_files_app(adapter))) as cli:
        for method, path in [
            ("get", "/v1/files"),
            ("get", "/v1/files/file_corrupt"),
            ("get", "/v1/files/file_corrupt/content"),
            ("delete", "/v1/files/file_corrupt"),
        ]:
            resp = await getattr(cli, method)(path)
            assert resp.status == 500, (method, path, resp.status, await resp.text())
            body = await resp.json()
            assert body["error"]["code"] == "storage_error"
            assert body["error"]["type"]
            assert body["error"]["message"]


@pytest.mark.asyncio
async def test_files_delete_oserror_is_storage_error_envelope(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    async with TestClient(TestServer(_files_app(adapter))) as cli:
        resp = await cli.post("/v1/files?filename=note.txt", data=b"hello files",
                              headers={"Content-Type": "text/plain"})
        assert resp.status == 200
        file_id = (await resp.json())["id"]
        with patch.object(Path, "unlink", side_effect=OSError("disk gone")):
            resp = await cli.delete(f"/v1/files/{file_id}")
        assert resp.status == 500
        body = await resp.json()
        assert body["error"]["code"] == "storage_error"
        assert body["error"]["type"]
        assert body["error"]["message"]


@pytest.mark.asyncio
async def test_files_unknown_ids_remain_404_with_empty_store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    async with TestClient(TestServer(_files_app(adapter))) as cli:
        for method, path in [
            ("get", "/v1/files/file_missing"),
            ("get", "/v1/files/file_missing/content"),
            ("delete", "/v1/files/file_missing"),
        ]:
            resp = await getattr(cli, method)(path)
            assert resp.status == 404, (method, path)
            assert (await resp.json())["error"]["code"] == "file_not_found"
