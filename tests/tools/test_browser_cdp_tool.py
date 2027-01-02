"""Unit tests for browser_cdp tool.

Uses a tiny in-process ``websockets`` server to simulate a CDP endpoint —
gives real protocol coverage (connect, send, recv, close) without needing
a real Chrome instance.
"""
from __future__ import annotations

import asyncio
import json
import threading
from typing import Any, Dict, List

import pytest

import websockets
from websockets.asyncio.server import serve

from tools import browser_cdp_tool
import requests
from browser import session_cdp as browser_session_cdp
from tools import browser_url_policy
from tools import browser_use_cli


# ---------------------------------------------------------------------------
# In-process CDP mock server
# ---------------------------------------------------------------------------


class _CDPServer:
    """A tiny CDP-over-WebSocket mock.

    Each client gets a greeting-free stream.  The server replies to each
    inbound request whose ``id`` is set, using the registered handler for
    that method.  If no handler is registered, returns a generic CDP error.
    """

    def __init__(self) -> None:
        self._handlers: dict[str, Any] = {}
        self._responses: list[dict[str, Any]] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: Any = None
        self._thread: threading.Thread | None = None
        self._host = "127.0.0.1"
        self._port = 0

    # --- handler registration --------------------------------------------

    def on(self, method: str, handler):
        """Register a handler ``handler(params, session_id) -> dict or Exception``."""
        self._handlers[method] = handler

    # --- lifecycle -------------------------------------------------------

    def start(self) -> str:
        ready = threading.Event()

        def _run() -> None:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)

            async def _handler(ws):
                try:
                    async for raw in ws:
                        msg = json.loads(raw)
                        call_id = msg.get("id")
                        method = msg.get("method", "")
                        params = msg.get("params", {}) or {}
                        session_id = msg.get("sessionId")
                        self._responses.append(msg)

                        fn = self._handlers.get(method)
                        if fn is None:
                            reply = {
                                "id": call_id,
                                "error": {
                                    "code": -32601,
                                    "message": f"No handler for {method}",
                                },
                            }
                        else:
                            try:
                                result = fn(params, session_id)
                                if isinstance(result, Exception):
                                    raise result
                                reply = {"id": call_id, "result": result}
                            except Exception as exc:
                                reply = {
                                    "id": call_id,
                                    "error": {"code": -1, "message": str(exc)},
                                }
                        if session_id:
                            reply["sessionId"] = session_id
                        await ws.send(json.dumps(reply))
                except websockets.exceptions.ConnectionClosed:
                    pass

            async def _serve() -> None:
                self._server = await serve(_handler, self._host, 0)
                sock = next(iter(self._server.sockets))
                self._port = sock.getsockname()[1]
                ready.set()
                await self._server.wait_closed()

            try:
                self._loop.run_until_complete(_serve())
            finally:
                self._loop.close()

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        if not ready.wait(timeout=5.0):
            raise RuntimeError("CDP mock server failed to start within 5s")
        return f"ws://{self._host}:{self._port}/devtools/browser/mock"

    def stop(self) -> None:
        if self._loop and self._server:
            def _close() -> None:
                self._server.close()

            self._loop.call_soon_threadsafe(_close)
        if self._thread:
            self._thread.join(timeout=3.0)

    def received(self) -> list[dict[str, Any]]:
        return list(self._responses)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cdp_server(monkeypatch):
    """Start a CDP mock and route tool resolution to it."""
    server = _CDPServer()
    ws_url = server.start()
    monkeypatch.setattr(
        browser_cdp_tool, "_resolve_cdp_endpoint", lambda: ws_url
    )
    try:
        yield server
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_missing_method_returns_error():
    result = json.loads(browser_cdp_tool.browser_cdp(method=""))
    assert "error" in result
    assert "method" in result["error"].lower()
    assert result.get("cdp_docs") == browser_cdp_tool.CDP_DOCS_URL




# ---------------------------------------------------------------------------
# Endpoint resolution
# ---------------------------------------------------------------------------


def test_no_endpoint_returns_helpful_error(monkeypatch):
    monkeypatch.setattr(browser_cdp_tool, "_resolve_cdp_endpoint", lambda: "")
    result = json.loads(browser_cdp_tool.browser_cdp(method="Target.getTargets"))
    assert "error" in result
    assert "/browser connect" in result["error"]
    assert result.get("cdp_docs") == browser_cdp_tool.CDP_DOCS_URL


def test_websockets_missing_returns_error(monkeypatch):
    monkeypatch.setattr(browser_cdp_tool, "_WS_AVAILABLE", False)
    result = json.loads(browser_cdp_tool.browser_cdp(method="Target.getTargets"))
    assert "error" in result
    assert "websockets" in result["error"].lower()


# ---------------------------------------------------------------------------
# Happy-path: browser-level call
# ---------------------------------------------------------------------------


def test_browser_level_redacts_secret_result(cdp_server):
    fake_key = "sk-" + "CDPSECRETRESULT1234567890"
    cdp_server.on(
        "Runtime.evaluate",
        lambda params, sid: {"result": {"type": "string", "value": fake_key}},
    )

    result = json.loads(browser_cdp_tool.browser_cdp(method="Runtime.evaluate"))

    assert result["success"] is True
    serialized = json.dumps(result)
    assert "CDPSECRETRESULT" not in serialized
    assert result["result"]["result"]["value"].startswith("sk-")


class _FakeSupervisor:
    """Minimal live supervisor: one OOPIF frame with its own session on a real loop."""

    def __init__(self, loop, response):
        self._loop = loop
        self._state_lock = threading.Lock()
        self._frames: dict = {}
        self._response = response
        self._page_sessions = {"page-sid": "PAGE"}
        self.resolve_target_session = {"PAGE": "page-sid", "oopif-1": "child-sid"}.get
        self.has_driven_page = False
        self.driven: list = []

    def set_driven_target(self, target_id, *, by_exec: bool = True):
        self.has_driven_page = True
        self.driven.append((target_id, by_exec))

    def snapshot(self):
        return type("Snap", (), {"frame_tree": {"top": {"frame_id": "oopif-1", "session_id": "child-sid"}}})()

    async def _cdp(self, method, params, session_id=None, timeout=None):
        if isinstance(self._response, Exception):
            raise self._response
        return {"result": self._response}


@pytest.fixture
def fake_supervisor(monkeypatch):
    from browser import supervisor as browser_supervisor

    loop = asyncio.new_event_loop()
    running = threading.Event()
    loop.call_soon(running.set)  # fires only once run_forever() is actually running
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    assert running.wait(timeout=5), "supervisor loop never started"
    holder: dict = {}
    monkeypatch.setattr(browser_supervisor.SUPERVISOR_REGISTRY, "get", lambda task_id, **kw: holder.get("sup"))

    def install(response):
        holder["sup"] = _FakeSupervisor(loop, response)

    yield install
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    loop.close()


def test_frame_id_route_redacts_secret_result(fake_supervisor):
    """The OOPIF/supervisor route returns page content too; it must get the same redaction (#80755)."""
    fake_key = "sk-" + "CDPFRAMESECRET1234567890"
    fake_supervisor({"result": {"type": "string", "value": fake_key}})

    result = json.loads(browser_cdp_tool._browser_cdp_via_supervisor(
        task_id="default", frame_id="oopif-1", method="Runtime.evaluate", params={}, timeout=5))

    assert result["success"] is True
    assert "CDPFRAMESECRET" not in json.dumps(result)
    assert result["result"]["result"]["value"].startswith("sk-")


def test_frame_id_route_screenshot_base64_passes_through(fake_supervisor):
    data = "sk-" + "LOOKSLIKEAKEYBUTISPIXELS1234567890"
    fake_supervisor({"data": data})

    result = json.loads(browser_cdp_tool._browser_cdp_via_supervisor(
        task_id="default", frame_id="oopif-1", method="Page.captureScreenshot", params={}, timeout=5))

    assert result["result"]["data"] == data


def test_frame_id_route_attaches_the_configured_cdp_override(fake_supervisor, monkeypatch):
    """browser.cdp_url set without browser_exec: the supervisor is attached on demand for frame_id
    routing instead of reporting that none is attached (#179925)."""
    calls = []

    def attach(task_id):
        calls.append(task_id)
        fake_supervisor({"result": {"type": "string", "value": "ok"}})

    monkeypatch.setattr(browser_session_cdp, "ensure_cdp_supervisor", attach)

    result = json.loads(browser_cdp_tool._browser_cdp_via_supervisor(
        task_id="default", frame_id="oopif-1", method="Runtime.evaluate", params={}, timeout=5))

    assert result["success"] is True
    assert calls == ["default"]


def test_frame_id_route_attaches_the_second_tab_target(fake_supervisor):
    """A frame id read from Page.getFrameTree on a tab the supervisor never attached: attach that
    target and route into it instead of refusing (two-tab case, #179925)."""
    fake_supervisor({"result": {"type": "string", "value": "ok"}})
    from browser.supervisor import SUPERVISOR_REGISTRY

    supervisor = SUPERVISOR_REGISTRY.get("default")
    supervisor.snapshot = lambda: type("Top", (), {"frame_tree": {"top": {"frame_id": "tab-1-top"}}})()
    attached = []

    def attach(frame_id, *, timeout=None):
        attached.append((frame_id, timeout))
        return {"frame_id": frame_id, "session_id": "child-2", "is_oopif": True}

    supervisor.attach_frame = attach

    result = json.loads(browser_cdp_tool._browser_cdp_via_supervisor(
        task_id="default", frame_id="oopif-2", method="Runtime.evaluate", params={}, timeout=5))

    assert result["success"] is True
    assert result["session_id"] == "child-2"
    assert attached == [("oopif-2", 5)]  # the tool's timeout reaches the discovery call


def test_frame_id_route_refuses_when_no_endpoint_is_configured(fake_supervisor, monkeypatch):
    """No override and no session: the refusal stays (frame_id routing never falls back to argv)."""
    monkeypatch.setattr(browser_session_cdp, "ensure_cdp_supervisor", lambda task_id: None)

    result = json.loads(browser_cdp_tool._browser_cdp_via_supervisor(
        task_id="default", frame_id="oopif-1", method="Runtime.evaluate", params={}, timeout=5))

    assert "No CDP supervisor" in result["error"]


def test_frame_id_route_reattaches_a_detached_oopif(fake_supervisor):
    """An OOPIF whose child session went away (detached iframe target): re-attach and route there."""
    fake_supervisor({"result": {"type": "string", "value": "ok"}})
    from browser.supervisor import SUPERVISOR_REGISTRY

    supervisor = SUPERVISOR_REGISTRY.get("default")
    supervisor.snapshot = lambda: type("Top", (), {"frame_tree": {"top": {"frame_id": "tab-1-top"}}})()
    supervisor._frames = {
        "oopif-1": type("Frame", (), {"to_dict": lambda self: {"frame_id": "oopif-1", "is_oopif": True}})(),
    }
    reattached = []

    def attach(frame_id, *, timeout=None):
        reattached.append((frame_id, timeout))
        return {"frame_id": frame_id, "session_id": "child-new", "is_oopif": True}

    supervisor.attach_frame = attach

    result = json.loads(browser_cdp_tool._browser_cdp_via_supervisor(
        task_id="default", frame_id="oopif-1", method="Runtime.evaluate", params={}, timeout=5))

    assert result["success"] is True
    assert result["session_id"] == "child-new"
    assert reattached == [("oopif-1", 5)]  # a re-attach gets the same timeout as the call


def test_screenshot_base64_passes_through_unredacted(cdp_server):
    """The Fernet pattern matches arbitrary spans inside base64 payloads —
    a screenshot whose base64 contains "gAAAA..." must stay byte-identical
    instead of being collapsed to "first6...last4" (#94138)."""
    # Real-world shape: the Fernet pattern fires when "gAAAA" follows a "+"
    # or "/" inside the base64 stream (word-boundary requirement).
    shot_b64 = "iVBORw0KGgoAAAANSUhEUg+" + "gAAAA" + "B" * 60 + "=="
    cdp_server.on(
        "Page.captureScreenshot",
        lambda params, sid: {"data": shot_b64},
    )

    result = json.loads(browser_cdp_tool.browser_cdp(method="Page.captureScreenshot"))

    assert result["success"] is True
    assert result["result"]["data"] == shot_b64


def test_print_to_pdf_base64_passes_through_unredacted(cdp_server):
    pdf_b64 = "JVBERi0xLjcK/" + "gAAAA" + "C" * 60 + "="
    cdp_server.on(
        "Page.printToPDF",
        lambda params, sid: {"data": pdf_b64},
    )

    result = json.loads(browser_cdp_tool.browser_cdp(method="Page.printToPDF"))

    assert result["success"] is True
    assert result["result"]["data"] == pdf_b64


def test_binary_payload_flag_keeps_secret_redaction_off_method_list(cdp_server):
    """Fail-closed pin: methods without a binary payload field keep full
    secret redaction; the listed methods pass their payload through."""
    fake_key = "sk-" + "CDPSECRETSTILLREDACTED1234567890"
    cdp_server.on(
        "Runtime.evaluate",
        lambda params, sid: {"result": {"type": "string", "value": fake_key}},
    )
    cdp_server.on(
        "Page.captureScreenshot",
        lambda params, sid: {"data": "gAAAA" + "B" * 60},
    )

    text_result = json.loads(browser_cdp_tool.browser_cdp(method="Runtime.evaluate"))
    assert "CDPSECRETSTILLREDACTED" not in json.dumps(text_result)

    shot_result = json.loads(
        browser_cdp_tool.browser_cdp(method="Page.captureScreenshot")
    )
    assert shot_result["result"]["data"] == "gAAAA" + "B" * 60


def test_binary_payload_field_sibling_string_still_redacted(cdp_server):
    """Path-scoped exemption: on a binary-bearing result only the payload
    field skips redaction; a sibling string keeps full secret redaction,
    proving the exemption cannot widen to the whole result object."""
    fake_key = "sk-" + "CDPSECRETSIBLING1234567890"
    shot_b64 = "iVBORw0KGgoAAAANSUhEUg+" + "gAAAA" + "B" * 60 + "=="
    cdp_server.on(
        "Page.captureScreenshot",
        lambda params, sid: {"data": shot_b64, "note": fake_key},
    )

    result = json.loads(browser_cdp_tool.browser_cdp(method="Page.captureScreenshot"))

    assert result["success"] is True
    assert result["result"]["data"] == shot_b64
    assert "CDPSECRETSIBLING" not in json.dumps(result)
    assert result["result"]["note"].startswith("sk-")


def test_get_response_body_base64_discriminator_passes_through(cdp_server):
    """Network.getResponseBody with base64Encoded: true — the body is opaque
    base64 bytes and must remain byte-identical (#94138 review on #94142)."""
    body_b64 = "q9Z7" + "gAAAA" + "B" * 60 + "=="
    cdp_server.on(
        "Network.getResponseBody",
        lambda params, sid: {"body": body_b64, "base64Encoded": True},
    )

    result = json.loads(
        browser_cdp_tool.browser_cdp(method="Network.getResponseBody")
    )

    assert result["success"] is True
    assert result["result"]["body"] == body_b64


def test_get_response_body_text_discriminator_still_redacts(cdp_server):
    """Same method with base64Encoded: false — the body is text and a real
    secret in it must still be redacted."""
    fake_key = "sk-" + "CDPSECRETBODY1234567890"
    cdp_server.on(
        "Network.getResponseBody",
        lambda params, sid: {"body": f"leak {fake_key} here", "base64Encoded": False},
    )

    result = json.loads(
        browser_cdp_tool.browser_cdp(method="Network.getResponseBody")
    )

    assert result["success"] is True
    assert "CDPSECRETBODY" not in json.dumps(result)


def test_io_read_base64_discriminator_passes_through(cdp_server):
    """IO.read honors the same discriminator contract for its data field."""
    chunk_b64 = "AAA" + "gAAAA" + "C" * 60 + "="
    cdp_server.on(
        "IO.read",
        lambda params, sid: {"data": chunk_b64, "base64Encoded": True, "eof": True},
    )

    result = json.loads(browser_cdp_tool.browser_cdp(method="IO.read"))

    assert result["success"] is True
    assert result["result"]["data"] == chunk_b64
    assert result["result"]["eof"] is True


def test_fetch_get_response_body_base64_discriminator_passes_through(cdp_server):
    """Fetch.getResponseBody pins the same body/base64Encoded contract."""
    body_b64 = "zz7+" + "gAAAA" + "D" * 60 + "=="
    cdp_server.on(
        "Fetch.getResponseBody",
        lambda params, sid: {"body": body_b64, "base64Encoded": True},
    )

    result = json.loads(
        browser_cdp_tool.browser_cdp(method="Fetch.getResponseBody")
    )

    assert result["success"] is True
    assert result["result"]["body"] == body_b64


def test_runtime_evaluate_spoofed_base64_flag_still_redacts(cdp_server):
    """base64Encoded is trusted ONLY on the protocol-defined carrier paths.
    A Runtime.evaluate by-value object carrying
    {"base64Encoded": true, "data": "<secret>"} is untrusted nested JSON —
    the secret must still be redacted (second review on #94142)."""
    fake_key = "sk-" + "CDPSPOOFEDFLAG1234567890"
    cdp_server.on(
        "Runtime.evaluate",
        lambda params, sid: {
            "result": {
                "type": "object",
                "value": {"base64Encoded": True, "data": fake_key},
            }
        },
    )

    result = json.loads(browser_cdp_tool.browser_cdp(method="Runtime.evaluate"))

    assert result["success"] is True
    assert "CDPSPOOFEDFLAG" not in json.dumps(result)


def test_stream_resource_content_unflagged_buffered_data_passes_through(cdp_server):
    """Network.streamResourceContent returns bare binary bufferedData with no
    base64Encoded sibling — declared-binary path, must stay byte-identical."""
    chunk_b64 = "Q2FjaGU/" + "gAAAA" + "E" * 60 + "=="
    cdp_server.on(
        "Network.streamResourceContent",
        lambda params, sid: {"bufferedData": chunk_b64},
    )

    result = json.loads(
        browser_cdp_tool.browser_cdp(method="Network.streamResourceContent")
    )

    assert result["success"] is True
    assert result["result"]["bufferedData"] == chunk_b64


def test_get_request_post_data_flagged_passes_through(cdp_server):
    """Network.getRequestPostData's postData honors its base64Encoded
    discriminator on the trusted result path."""
    post_b64 = "cG9zdA==" + "gAAAA" + "F" * 60 + "="
    cdp_server.on(
        "Network.getRequestPostData",
        lambda params, sid: {"postData": post_b64, "base64Encoded": True},
    )

    result = json.loads(
        browser_cdp_tool.browser_cdp(method="Network.getRequestPostData")
    )

    assert result["success"] is True
    assert result["result"]["postData"] == post_b64


def test_get_request_post_data_unflagged_still_redacts(cdp_server):
    fake_key = "sk-" + "CDPPOSTDATASECRET1234567890"
    cdp_server.on(
        "Network.getRequestPostData",
        lambda params, sid: {
            "postData": f"leak {fake_key} here",
            "base64Encoded": False,
        },
    )

    result = json.loads(
        browser_cdp_tool.browser_cdp(method="Network.getRequestPostData")
    )

    assert result["success"] is True
    assert "CDPPOSTDATASECRET" not in json.dumps(result)


def test_nested_unflagged_binary_path_passes_through(cdp_server):
    """CacheStorage.requestCachedResponse.response.body is a nested binary
    carrier — the path must exempt the nested field while unrelated nested
    text keeps redaction."""
    fake_key = "sk-" + "CDPNESTEDSECRET1234567890"
    body_b64 = "SUNBRQ/" + "gAAAA" + "G" * 60 + "=="
    cdp_server.on(
        "CacheStorage.requestCachedResponse",
        lambda params, sid: {
            "response": {
                "url": "https://example.test/x",
                "body": body_b64,
                "note": fake_key,
            }
        },
    )

    result = json.loads(
        browser_cdp_tool.browser_cdp(method="CacheStorage.requestCachedResponse")
    )

    assert result["success"] is True
    assert result["result"]["response"]["body"] == body_b64
    assert "CDPNESTEDSECRET" not in json.dumps(result)


# ---------------------------------------------------------------------------
# Private-network guard
# ---------------------------------------------------------------------------


PRIVATE_URL = "http://169.254.169.254/latest/meta-data/"


def test_runtime_evaluate_blocked_when_current_page_is_private(monkeypatch):
    calls = []

    monkeypatch.setattr(
        browser_cdp_tool,
        "_resolve_cdp_endpoint",
        lambda: "ws://127.0.0.1:9222/devtools/browser/mock",
    )


    monkeypatch.setattr(browser_url_policy, "eval_ssrf_guard_active", lambda: True)
    monkeypatch.setattr(browser_cdp_tool, "_current_page_private_url", lambda endpoint, target_id: PRIVATE_URL)

    async def fake_call(*args, **kwargs):
        calls.append((args, kwargs))
        return {"result": {"value": "private data"}}

    monkeypatch.setattr(browser_cdp_tool, "_cdp_call", fake_call)

    result = json.loads(
        browser_cdp_tool.browser_cdp(
            method="Runtime.evaluate",
            params={"expression": "document.body.innerText"},
            task_id="task-1",
        )
    )

    assert "error" in result
    assert PRIVATE_URL in result["error"]
    assert "private or internal address" in result["error"]
    assert calls == []


def test_frame_id_route_blocked_when_current_page_is_private(monkeypatch):
    """frame_id routing (OOPIF via supervisor) must not bypass the guard
    applied to the stateless path — same private-page boundary either way."""
    supervisor_calls = []


    monkeypatch.setattr(browser_url_policy, "eval_ssrf_guard_active", lambda: True)
    monkeypatch.setattr(browser_cdp_tool, "_current_page_private_url", lambda endpoint, target_id: PRIVATE_URL)

    def fake_supervisor_route(**kwargs):
        supervisor_calls.append(kwargs)
        return json.dumps({"success": True, "result": {"value": "private data"}})

    monkeypatch.setattr(
        browser_cdp_tool, "_browser_cdp_via_supervisor", fake_supervisor_route
    )

    result = json.loads(
        browser_cdp_tool.browser_cdp(
            method="Runtime.evaluate",
            params={"expression": "document.body.innerText"},
            frame_id="frame-1",
            task_id="task-1",
        )
    )

    assert "error" in result
    assert PRIVATE_URL in result["error"]
    assert "private or internal address" in result["error"]
    assert supervisor_calls == []


def test_frame_id_route_allowed_when_page_is_not_private(monkeypatch):
    """Sanity check: the new guard call must not block ordinary frame_id
    routing when the current page isn't private."""
    supervisor_calls = []


    monkeypatch.setattr(browser_url_policy, "eval_ssrf_guard_active", lambda: True)
    monkeypatch.setattr(browser_cdp_tool, "_current_page_private_url", lambda endpoint, target_id: None)

    def fake_supervisor_route(**kwargs):
        supervisor_calls.append(kwargs)
        return json.dumps({"success": True, "result": {"value": "ok"}})

    monkeypatch.setattr(
        browser_cdp_tool, "_browser_cdp_via_supervisor", fake_supervisor_route
    )

    result = json.loads(
        browser_cdp_tool.browser_cdp(
            method="Runtime.evaluate",
            params={"expression": "document.title"},
            frame_id="frame-1",
            task_id="task-1",
        )
    )

    assert result.get("success") is True
    assert len(supervisor_calls) == 1


def test_target_id_route_blocked_when_current_page_is_private(monkeypatch):
    """target_id supervisor routing must not bypass the private-page guard —
    same boundary as the stateless and frame_id paths."""
    supervisor_calls = []
    stateless_calls = []

    monkeypatch.setattr(
        browser_cdp_tool,
        "_resolve_cdp_endpoint",
        lambda: "ws://127.0.0.1:9222/devtools/browser/mock",
    )

    monkeypatch.setattr(browser_url_policy, "eval_ssrf_guard_active", lambda: True)
    monkeypatch.setattr(browser_cdp_tool, "_current_page_private_url", lambda endpoint, target_id: PRIVATE_URL)

    def fake_target_route(**kwargs):
        supervisor_calls.append(kwargs)
        return json.dumps({"success": True, "result": {"value": "private data"}})

    monkeypatch.setattr(
        browser_cdp_tool, "_browser_cdp_target_via_supervisor", fake_target_route
    )

    async def fake_call(*args, **kwargs):
        stateless_calls.append((args, kwargs))
        return {"result": {"value": "private data"}}

    monkeypatch.setattr(browser_cdp_tool, "_cdp_call", fake_call)

    result = json.loads(
        browser_cdp_tool.browser_cdp(
            method="Runtime.evaluate",
            params={"expression": "document.body.innerText"},
            target_id="TARGET-1",
            task_id="task-1",
        )
    )

    assert "error" in result
    assert PRIVATE_URL in result["error"]
    assert "private or internal address" in result["error"]
    assert supervisor_calls == []
    assert stateless_calls == []


def test_target_id_route_falls_back_to_stateless_without_supervisor(cdp_server):
    """No live supervisor for the task → target_id path uses the legacy
    stateless attach flow unchanged (and reports no session_id)."""
    cdp_server.on(
        "Target.attachToTarget", lambda params, sid: {"sessionId": "sess-1"}
    )
    cdp_server.on(
        "Runtime.evaluate", lambda params, sid: {"result": {"value": 7}}
    )

    result = json.loads(
        browser_cdp_tool.browser_cdp(
            method="Runtime.evaluate",
            params={"expression": "3 + 4", "returnByValue": True},
            target_id="TARGET-STATELESS",
            task_id="no-supervisor-task",
        )
    )

    assert result.get("success") is True
    assert result.get("target_id") == "TARGET-STATELESS"
    assert "session_id" not in result


def test_target_id_lookup_follows_focus_page_repoint():
    """After ``focus_page`` re-points the supervisor to another tab (the vault
    login/checkout flow), a target id resolves only to its own page: the
    supervisor's page target id follows the focused tab, and the old page's id
    never resolves to the focused tab's session."""
    from agent.vault_store import normalize_origin
    from browser.supervisor import CDPSupervisor

    sup = object.__new__(CDPSupervisor)
    sup._state_lock = threading.Lock()
    sup._active = True
    sup._page_target_id = "TARGET-START"
    sup._page_session_id = "sess-start"
    sup._page_sessions = {"sess-start": "TARGET-START"}
    sup._driven_target_id = None
    sup._exec_target_id = None
    sup._frames = {}
    sup._pending_dialogs = {}
    sup._recent_dialogs = []
    sup.cdp_url = "ws://127.0.0.1:9/devtools/browser/test"
    sup.task_id = "task-1"

    login_url = "https://shop.example/login"

    async def _fake_cdp(method, params=None, *, session_id=None, timeout=10.0):
        if method == "Target.getTargets":
            return {"result": {"targetInfos": [
                {"targetId": "TARGET-START", "type": "page", "url": "about:blank"},
                {"targetId": "TARGET-LOGIN", "type": "page", "url": login_url},
            ]}}
        if method == "Target.attachToTarget":
            assert params["targetId"] == "TARGET-LOGIN"
            return {"result": {"sessionId": "sess-login"}}
        return {"result": {}}

    async def _noop(*_args, **_kwargs):
        return None

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    sup._cdp = _fake_cdp  # type: ignore[method-assign]
    sup._enable_page_domains = _noop  # type: ignore[method-assign]
    sup._install_dialog_bridge = _noop  # type: ignore[method-assign]
    sup._loop = loop

    try:
        assert sup.focus_page(normalize_origin(login_url))["ok"] is True
        published = sup._page_target_id
        login_session = sup.resolve_target_session("TARGET-LOGIN")
        start_session = sup.resolve_target_session("TARGET-START")
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)

    assert published == "TARGET-LOGIN"
    assert login_session == "sess-login"
    assert start_session != "sess-login"


def test_target_id_route_via_supervisor_redacts_secret_result(monkeypatch):
    """The supervisor-backed target payload redacts its result like the
    stateless payload does — supervisor routing must not become the
    unredacted sibling path."""
    import asyncio as _asyncio
    import threading as _threading

    from browser.supervisor import CDPSupervisor

    sup = object.__new__(CDPSupervisor)
    sup._state_lock = _threading.Lock()
    sup._active = True
    sup._page_target_id = "TARGET-PAGE"
    sup._page_session_id = "sess-page"
    sup._page_sessions = {}
    sup._frames = {}

    loop = _asyncio.new_event_loop()

    def _runner():
        _asyncio.set_event_loop(loop)
        loop.run_forever()

    thread = _threading.Thread(target=_runner, daemon=True)
    thread.start()

    fake_key = "sk-" + "CDPSECRETRESULT1234567890"

    async def _fake_cdp(method, params=None, *, session_id=None, timeout=10.0):
        return {"result": {"result": {"type": "string", "value": fake_key}}}

    sup._cdp = _fake_cdp  # type: ignore[method-assign]
    sup._loop = loop

    class _Registry:
        def get(self, task_id, *, touch=False):
            return sup

    monkeypatch.setattr(
        "browser.supervisor.SUPERVISOR_REGISTRY", _Registry()
    )

    try:
        result = json.loads(
            browser_cdp_tool._browser_cdp_target_via_supervisor(
                task_id="task-1",
                target_id="TARGET-PAGE",
                method="Runtime.evaluate",
                params={"expression": "leak()"},
                timeout=5.0,
            )
        )
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)

    assert result["success"] is True
    assert result["session_id"] == "sess-page"
    serialized = json.dumps(result)
    assert "CDPSECRETRESULT" not in serialized
    assert result["result"]["result"]["value"].startswith("sk-")


@pytest.mark.parametrize("target_id, driven", [("PAGE", [("PAGE", False)]), ("oopif-1", [])])
def test_target_id_route_records_an_inspected_page(fake_supervisor, monkeypatch, target_id, driven):
    """A call answered on the supervisor's socket keeps the same books as the stateless route: the
    supervisor is in use (idle clock refreshed) and a page, never an iframe, becomes the task's own."""
    from browser.supervisor import SUPERVISOR_REGISTRY

    fake_supervisor({"result": {"value": 1}})
    sup, touched = SUPERVISOR_REGISTRY.get("default"), []
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "get",
                        lambda task_id, *, touch=False: touched.append(touch) or sup)

    result = json.loads(browser_cdp_tool._browser_cdp_target_via_supervisor(
        task_id="default", target_id=target_id, method="Runtime.evaluate", params={}, timeout=5))

    assert result["connection"] == "supervisor"
    assert touched == [True]
    assert sup.driven == driven


def test_target_id_route_error_masks_the_endpoint_token(fake_supervisor, caplog):
    token = "CDPPATHTOKEN1234567890abcdefghijklmnop"
    fake_supervisor(RuntimeError(f"lost wss://gw.example/cdp/{token}/devtools/browser/x"))

    with caplog.at_level("DEBUG"):
        result = browser_cdp_tool._browser_cdp_target_via_supervisor(
            task_id="default", target_id="PAGE", method="Runtime.evaluate", params={}, timeout=5)

    assert "CDP call via supervisor failed" in result
    assert token not in result
    assert token not in caplog.text


def test_discovery_without_target_id_routes_via_supervisor(monkeypatch):
    """Browser-level calls (no target_id — e.g. Target.getTargets
    discovery) must ride the supervisor's WebSocket too. A stateless
    discovery call on a Browserless-style backend enumerates a *different*
    private browser than the one target_id-routed calls execute in, so the
    reported Target.getTargets → target_id workflow only becomes coherent
    when both shapes share the supervisor connection."""
    import asyncio as _asyncio
    import threading as _threading

    from browser.supervisor import CDPSupervisor

    sup = object.__new__(CDPSupervisor)
    sup._state_lock = _threading.Lock()
    sup._active = True
    sup._page_target_id = "TARGET-PAGE"
    sup._page_session_id = "sess-page"
    sup._page_sessions = {}
    sup._frames = {}

    loop = _asyncio.new_event_loop()

    def _runner():
        _asyncio.set_event_loop(loop)
        loop.run_forever()

    thread = _threading.Thread(target=_runner, daemon=True)
    thread.start()

    seen = []

    async def _fake_cdp(method, params=None, *, session_id=None, timeout=10.0):
        seen.append({"method": method, "session_id": session_id})
        return {
            "result": {
                "targetInfos": [{"targetId": "TARGET-PAGE", "type": "page"}]
            }
        }

    sup._cdp = _fake_cdp  # type: ignore[method-assign]
    sup._loop = loop

    class _Registry:
        def get(self, task_id, *, touch=False):
            return sup

    monkeypatch.setattr(
        "browser.supervisor.SUPERVISOR_REGISTRY", _Registry()
    )
    monkeypatch.setattr(
        browser_cdp_tool,
        "_resolve_cdp_endpoint",
        lambda: "ws://127.0.0.1:9222/devtools/browser/mock",
    )

    async def _no_stateless(*args, **kwargs):
        pytest.fail("stateless _cdp_call must not run while a supervisor is live")

    monkeypatch.setattr(browser_cdp_tool, "_cdp_call", _no_stateless)

    try:
        result = json.loads(
            browser_cdp_tool.browser_cdp(
                method="Target.getTargets",
                task_id="task-1",
            )
        )
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)

    assert result["success"] is True
    assert result["connection"] == "supervisor"
    # Browser-level dispatch: no sessionId on the wire, no session in the payload.
    assert seen == [{"method": "Target.getTargets", "session_id": None}]
    assert "session_id" not in result
    assert "target_id" not in result
    infos = result["result"]["targetInfos"]
    assert infos[0]["targetId"] == "TARGET-PAGE"


def test_discovery_without_supervisor_falls_back_to_stateless(cdp_server):
    """No live supervisor → browser-level calls keep the legacy stateless
    connection (the plain-Chrome path, where every connection sees the
    shared browser)."""
    cdp_server.on(
        "Target.getTargets",
        lambda params, sid: {
            "targetInfos": [{"targetId": "TARGET-SHARED", "type": "page"}]
        },
    )

    result = json.loads(
        browser_cdp_tool.browser_cdp(
            method="Target.getTargets",
            task_id="no-supervisor-task",
        )
    )

    assert result.get("success") is True
    assert result.get("connection") != "supervisor"
    assert result["result"]["targetInfos"][0]["targetId"] == "TARGET-SHARED"


def test_page_navigate_to_private_url_blocked_before_cdp(monkeypatch):
    calls = []

    monkeypatch.setattr(
        browser_cdp_tool,
        "_resolve_cdp_endpoint",
        lambda: "ws://127.0.0.1:9222/devtools/browser/mock",
    )


    monkeypatch.setattr(browser_url_policy, "eval_ssrf_guard_active", lambda: True)

    async def fake_call(*args, **kwargs):
        calls.append((args, kwargs))
        return {"frameId": "f"}

    monkeypatch.setattr(browser_cdp_tool, "_cdp_call", fake_call)

    result = json.loads(
        browser_cdp_tool.browser_cdp(
            method="Page.navigate",
            params={"url": PRIVATE_URL},
            task_id="task-1",
        )
    )

    assert "error" in result
    assert PRIVATE_URL in result["error"]
    assert calls == []


@pytest.mark.parametrize(("page_url", "blocked"), [(PRIVATE_URL, True), ("https://93.184.216.34/", False)])
def test_page_url_probe_reads_the_target_over_the_same_endpoint(monkeypatch, cdp_server, page_url, blocked):
    """The private-page probe reads the acted-on page's URL from Target.getTargets on the same CDP
    endpoint: a private page refuses page-reading methods before they are sent; a public one runs."""
    cdp_server.on("Target.getTargets", lambda params, sid: {"targetInfos": [
        {"targetId": "other", "type": "page", "url": "https://example.org/"},
        {"targetId": "tab-1", "type": "page", "url": page_url},
    ]})
    cdp_server.on("Target.attachToTarget", lambda params, sid: {"sessionId": "s-1"})
    cdp_server.on("Runtime.evaluate", lambda params, sid: {"result": {"value": "page text"}})
    monkeypatch.setattr(browser_url_policy, "eval_ssrf_guard_active", lambda: True)

    result = json.loads(browser_cdp_tool.browser_cdp(
        method="Runtime.evaluate", params={"expression": "document.body.innerText"}, target_id="tab-1"))

    evaluated = [m for m in cdp_server.received() if m.get("method") == "Runtime.evaluate"]
    if blocked:
        assert PRIVATE_URL in result["error"] and "private or internal address" in result["error"]
        assert evaluated == []
    else:
        assert result["success"] is True
        assert len(evaluated) == 1


PUBLIC_PAGE = "https://93.184.216.34/"


@pytest.mark.parametrize(("target_id", "page_url", "blocked"), [
    ("worker-1", PRIVATE_URL, True),      # SharedWorker of a private page: fetch('/') reads that page
    ("bogus-id", PRIVATE_URL, True),      # unknown target: cannot prove it is not the private page
    (None, PRIVATE_URL, True),            # browser-level call spans every page
    ("worker-1", PUBLIC_PAGE, False),     # every page public: the worker runs
])
def test_non_page_target_fails_closed_while_any_page_is_private(monkeypatch, cdp_server, target_id, page_url,
                                                                 blocked):
    """A non-page / unknown target carries some page's origin, so page-reading CDP refuses it while any page
    target is private, and runs it when every page is public."""
    cdp_server.on("Target.getTargets", lambda params, sid: {"targetInfos": [
        {"targetId": "tab-public", "type": "page", "url": PUBLIC_PAGE},
        {"targetId": "tab-2", "type": "page", "url": page_url},
        {"targetId": "newtab", "type": "page", "url": "chrome://newtab/"},
        {"targetId": "worker-1", "type": "shared_worker", "url": ""},
    ]})
    cdp_server.on("Target.attachToTarget", lambda params, sid: {"sessionId": "s-1"})
    cdp_server.on("Runtime.evaluate", lambda params, sid: {"result": {"value": "page body"}})
    monkeypatch.setattr(browser_url_policy, "eval_ssrf_guard_active", lambda: True)

    result = json.loads(browser_cdp_tool.browser_cdp(
        method="Runtime.evaluate", params={"expression": "fetch('/').then(r => r.text())"}, target_id=target_id))

    evaluated = [m for m in cdp_server.received() if m.get("method") == "Runtime.evaluate"]
    if blocked:
        assert PRIVATE_URL in result["error"] and evaluated == []
    else:
        assert result["success"] is True and len(evaluated) == 1


def test_frame_id_is_judged_by_its_own_target_not_the_first_page(monkeypatch, cdp_server):
    """frame_id routing checks the OOPIF's own target (frame id == iframe target id) and fails closed on a
    private page, even when the first page target is public."""
    supervisor_calls = []
    cdp_server.on("Target.getTargets", lambda params, sid: {"targetInfos": [
        {"targetId": "tab-public", "type": "page", "url": PUBLIC_PAGE},
        {"targetId": "tab-private", "type": "page", "url": PRIVATE_URL},
        {"targetId": "frame-1", "type": "iframe", "url": "https://93.184.216.35/embed"},
    ]})
    monkeypatch.setattr(browser_url_policy, "eval_ssrf_guard_active", lambda: True)
    monkeypatch.setattr(browser_cdp_tool, "_browser_cdp_via_supervisor",
                        lambda **kw: supervisor_calls.append(kw) or json.dumps({"success": True}))

    result = json.loads(browser_cdp_tool.browser_cdp(
        method="Runtime.evaluate", params={"expression": "document.title"}, frame_id="frame-1"))

    assert PRIVATE_URL in result["error"] and supervisor_calls == []


def test_unreadable_target_list_fails_closed(monkeypatch, cdp_server):
    """When the page URLs cannot be read the guard refuses instead of assuming the page is public."""
    cdp_server.on("Target.getTargets", lambda params, sid: RuntimeError("Target domain unavailable"))
    cdp_server.on("Runtime.evaluate", lambda params, sid: {"result": {"value": "page body"}})
    monkeypatch.setattr(browser_url_policy, "eval_ssrf_guard_active", lambda: True)

    result = json.loads(browser_cdp_tool.browser_cdp(
        method="Runtime.evaluate", params={"expression": "document.title"}))

    assert "could not read the browser's targets" in result["error"]
    assert not [m for m in cdp_server.received() if m.get("method") == "Runtime.evaluate"]


LOCAL_TAB = "http://127.0.0.1:3000/"


@pytest.mark.parametrize(("method", "params", "allowed"), [
    ("Target.createTarget", {"url": PUBLIC_PAGE}, True),
    ("Target.createTarget", {"url": "http://127.0.0.1:3000/admin"}, False),  # checked like Page.navigate
    ("Target.createTarget", {"url": PRIVATE_URL}, False),
    ("Target.createTarget", {"url": "about:blank"}, True),  # a blank tab, as Hermes's own helpers open
    ("Target.createTarget", {"url": ""}, True),
    ("Target.createTarget", {}, True),
    ("Target.createTarget", {"url": "file:///etc/passwd"}, False),  # every other non-http scheme stays refused
    ("Target.createTarget", {"url": "about:blank@127.0.0.1"}, False),
    ("Target.createTarget", {"url": "data:text/html,<script>fetch('http://127.0.0.1:3000/')</script>"}, False),
    ("Target.activateTarget", {"targetId": "tab-public"}, True),
    ("Target.closeTarget", {"targetId": "tab-public"}, True),
    ("Network.getAllCookies", {}, False),  # every other target-less call stays fail-closed
    ("Browser.setDownloadBehavior", {"behavior": "allow", "downloadPath": "/srv"}, False),
])
def test_tab_management_stays_usable_while_a_tab_is_private(monkeypatch, cdp_server, method, params, allowed):
    """One private tab (a local dev server) must not stop the model opening, switching or closing tabs; a
    new tab is blank or its url is held to Page.navigate's rule, and every other browser-level call is refused."""
    cdp_server.on("Target.getTargets", lambda params, sid: {"targetInfos": [
        {"targetId": "tab-public", "type": "page", "url": PUBLIC_PAGE},
        {"targetId": "tab-local", "type": "page", "url": LOCAL_TAB},
    ]})
    cdp_server.on(method, lambda params, sid: {"targetId": "new-tab"} if method == "Target.createTarget" else {})
    monkeypatch.setattr(browser_url_policy, "eval_ssrf_guard_active", lambda: True)

    result = json.loads(browser_cdp_tool.browser_cdp(method=method, params=params))

    sent = [m for m in cdp_server.received() if m.get("method") == method]
    if allowed:
        assert result["success"] is True and len(sent) == 1
    else:
        assert "private or internal address" in result["error"] and sent == []


def test_private_guard_inactive_does_not_probe(monkeypatch, cdp_server):
    cdp_server.on("Runtime.evaluate", lambda params, sid: {"result": {"value": "ok"}})


    monkeypatch.setattr(browser_url_policy, "eval_ssrf_guard_active", lambda: False)

    def fail_probe(endpoint, target_id):
        raise AssertionError("_current_page_private_url must not be probed")

    monkeypatch.setattr(browser_cdp_tool, "_current_page_private_url", fail_probe)

    result = json.loads(
        browser_cdp_tool.browser_cdp(
            method="Runtime.evaluate",
            params={"expression": "document.title"},
            task_id="task-1",
        )
    )

    assert result["success"] is True
    assert result["result"]["result"]["value"] == "ok"


# ---------------------------------------------------------------------------
# check_fn gating
# ---------------------------------------------------------------------------


def test_check_fn_does_not_probe_network(monkeypatch):
    """The availability gate must never hit the network: a stale/unreachable
    configured endpoint used to cost multiple blocking HTTP probes at every
    CLI/Desktop startup (tool-schema assembly), stalling launch by 10+ s."""

    def _boom(*a, **k):  # pragma: no cover — the assertion is that it's unused
        raise AssertionError("check_fn must not perform network I/O")

    monkeypatch.setattr(browser_use_cli, "browser_exec_available", lambda: True)
    monkeypatch.setattr(requests, "get", _boom)
    monkeypatch.setenv("BROWSER_CDP_URL", "http://127.0.0.1:9222")
    assert browser_cdp_tool._browser_cdp_check() is True


def test_check_fn_false_when_browser_requirements_fail(monkeypatch):
    """Even with a CDP URL, gate closes if the overall browser surface is
    unavailable (browser-harness not importable)."""

    monkeypatch.setattr(browser_use_cli, "browser_exec_available", lambda: False)
    monkeypatch.setattr(
        browser_session_cdp, "get_cdp_override_raw", lambda: "ws://localhost:9222/devtools/browser/x"
    )
    assert browser_cdp_tool._browser_cdp_check() is False
