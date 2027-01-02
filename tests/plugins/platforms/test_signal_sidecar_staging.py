"""Outbound paths must be readable by a sidecar without exposing Hermes' private filesystem."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from gateway.config import Platform, PlatformConfig, load_gateway_config
from gateway.outbound.send import _send_to_platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from plugins.platforms.signal.adapter import SignalAdapter
from plugins.platforms.signal.signal_rate_limit import SIGNAL_MAX_ATTACHMENTS_PER_MSG, _reset_scheduler


@pytest.fixture
def sidecar(tmp_path):
    shared = tmp_path.resolve() / "shared"
    shared.mkdir()
    received = []

    class Handler(BaseHTTPRequestHandler):
        reject = False
        remove_after_send = None

        def log_message(self, *_args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            paths = [Path(p) for p in request["params"].get("attachments", [])]
            # signal-cli can only open paths in its shared mount.
            readable = all(p.is_relative_to(shared) and p.is_file() for p in paths)
            if request["method"] == "send":
                received.append((paths, [p.read_bytes() for p in paths] if readable else None))
                if paths and self.remove_after_send:
                    self.remove_after_send.unlink(missing_ok=True)
            result = {"error": {"code": -1, "message": "attachment unavailable"}} if self.reject or not readable else {
                "result": {"timestamp": 123}}
            body = json.dumps({"jsonrpc": "2.0", "id": request["id"], **result}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _reset_scheduler()
    try:
        yield shared, received, Handler, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        _reset_scheduler()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["gateway", "batch", "standalone"])
@pytest.mark.parametrize("failure", [None, "rpc_error", "staging_error"])
async def test_outbound_staging_through_http(route, failure, sidecar, tmp_path, monkeypatch):
    shared, received, handler, url = sidecar
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    handler.reject = failure == "rpc_error"
    source = tmp_path / "private" / "chart.png"
    source.parent.mkdir()
    source.write_bytes(b"private attachment")
    existing = shared / "chart.png"
    existing.write_bytes(b"already shared attachment")
    staging_dir = shared
    if failure == "staging_error":
        staging_dir = tmp_path / "not-a-directory"
        staging_dir.write_bytes(b"misconfigured mount")
        backoff = AsyncMock()
        monkeypatch.setattr("asyncio.sleep", backoff)
    extra = {"http_url": url, "account": "+15551234567", "attachment_staging_dir": str(staging_dir)}
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(
        json.dumps({"platforms": {"signal": {"enabled": True, "extra": extra}}}), encoding="utf-8")
    config = load_gateway_config().platforms[Platform.SIGNAL]
    adapter = SignalAdapter(config)
    assert adapter.http_url == url
    async with httpx.AsyncClient() as client:
        adapter.client = client
        if route == "gateway":
            result = await adapter.send_image_file("+15557654321", str(source))
            success = result.success
        elif route == "batch":
            result = await adapter.send_multiple_images("+15557654321", [(source.as_uri(), ""), (existing.as_uri(), "")])
            success = result.success
        else:
            result = await _send_to_platform(Platform.SIGNAL, config, "+15557654321", "",
                                             media_files=[(str(source), False), (str(existing), False)])
            success = result.get("success", False)
    assert success is (failure is None)
    attachment_calls = [(paths, contents) for paths, contents in received if paths]
    if failure == "staging_error":
        error = result.get("error") if route == "standalone" else result.error
        assert str(staging_dir) in error
        assert not attachment_calls
        backoff.assert_not_awaited()
        assert source.read_bytes() == b"private attachment"
        assert existing.read_bytes() == b"already shared attachment"
        assert staging_dir.read_bytes() == b"misconfigured mount"
        return
    assert attachment_calls
    for paths, contents in attachment_calls:
        assert contents == ([b"private attachment"] if route == "gateway" else
                            [b"private attachment", b"already shared attachment"])
        assert paths[0].is_relative_to(shared) and paths[0].name == source.name
        assert paths[0] != existing
        if route != "gateway":
            assert paths[1] == existing
        assert all(not p.exists() for p in paths if p != existing)
    assert source.read_bytes() == b"private attachment"
    assert existing.read_bytes() == b"already shared attachment"
    assert list(shared.iterdir()) == [existing]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["gateway", "standalone"])
async def test_staging_failure_after_delivery_reports_partial_without_replay(route, sidecar, tmp_path):
    shared, received, handler, url = sidecar
    config = PlatformConfig(enabled=True, extra={
        "http_url": url, "account": "+15551234567", "attachment_staging_dir": str(shared)})
    chat_id = "+15557654321"
    source, removed = tmp_path / "image.png", tmp_path / "removed.png"
    source.write_bytes(b"image")
    removed.write_bytes(b"removed")
    # Both pass preflight. One disappears while the first batch is in flight.
    handler.remove_after_send = removed
    limit = SIGNAL_MAX_ATTACHMENTS_PER_MSG
    paths = [source] * limit + [source, removed]
    if route == "gateway":
        adapter = SignalAdapter(config)
        event = MessageEvent(text="", source=SessionSource(platform=Platform.SIGNAL, chat_id=chat_id))
        recorded = []
        async with httpx.AsyncClient() as client:
            adapter.client = client
            await adapter._send_image_batch(event, [(path.as_uri(), "") for path in paths], {}, 0, recorded.append)
        result, = recorded
        assert not result.success and adapter._is_partial_delivery(result)
        assert "removed.png" in result.error
        assert len(received) == 2 and not received[1][0]  # one failure notice
    else:
        result = await _send_to_platform(Platform.SIGNAL, config, chat_id, "",
                                         media_files=[(str(path), False) for path in paths])
        assert "removed.png" in result["error"]
        assert result["delivery"] == "partial"
        assert len(received) == 1
    assert received[0][1] == [b"image"] * limit
    assert source.read_bytes() == b"image"
    assert list(shared.iterdir()) == []


@pytest.mark.asyncio
async def test_partial_staging_failure_removes_only_temporary_copies(tmp_path):
    from plugins.platforms.signal.attachments import AttachmentStagingError, staged_signal_attachments

    source = tmp_path / "report.pdf"
    source.write_bytes(b"report")
    shared = tmp_path / "shared"
    with pytest.raises(AttachmentStagingError, match="removed.pdf"):
        async with staged_signal_attachments([str(source), str(tmp_path / "removed.pdf")], shared):
            pytest.fail("An incomplete batch must not be sent")
    assert source.read_bytes() == b"report"
    assert list(shared.iterdir()) == []
