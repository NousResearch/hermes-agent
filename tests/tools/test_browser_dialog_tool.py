"""``browser_dialog`` keeps the private-page rule ``browser_cdp`` applies to ``Page.handleJavaScriptDialog``.

A real ``CDPSupervisor`` talks to a local WebSocket server that sends the events Chromium sends when a
dialog opens; the test reads which answers reach the browser.
"""

from __future__ import annotations

import asyncio
import json
import stat
import threading
from urllib.parse import urlencode

import pytest
from websockets.asyncio.server import serve

from browser import session as browser_session
from browser import session_cloud
from browser.supervisor import SUPERVISOR_REGISTRY
from browser.supervisor_dialogs import DIALOG_BRIDGE_HOST
from tests.waiting import wait_until
from tools import browser_url_policy, browser_use_cli
from tools.browser_dialog_tool import browser_dialog

TASK = "dialog-page-rule"
PUBLIC = "https://93.184.216.34"
PRIVATE = "http://127.0.0.1:8080"
ANSWERS = ("Page.handleJavaScriptDialog", "Fetch.fulfillRequest")


class _Browser:
    """Just enough CDP for the supervisor to attach; records the dialog answers it is sent."""

    def __init__(self) -> None:
        self.answers: list[dict] = []
        self.loop = asyncio.new_event_loop()
        ready = threading.Event()
        threading.Thread(target=self._serve, args=(ready,), daemon=True).start()
        assert ready.wait(5)

    def _serve(self, ready: threading.Event) -> None:
        async def main():
            async with serve(self._handle, "127.0.0.1", 0) as server:
                self.url = f"ws://127.0.0.1:{next(iter(server.sockets)).getsockname()[1]}/devtools/browser/x"
                ready.set()
                await asyncio.Event().wait()

        self.loop.run_until_complete(main())

    async def _handle(self, ws) -> None:
        self.ws = ws
        results = {"Target.getTargets": {"targetInfos": [{"targetId": "T1", "type": "page", "url": PUBLIC}]},
                   "Target.attachToTarget": {"sessionId": "S1"}}
        async for raw in ws:
            msg = json.loads(raw)
            if msg["method"] in ANSWERS:
                self.answers.append(msg)
            await ws.send(json.dumps({"id": msg["id"], "result": results.get(msg["method"], {})}))

    def _event(self, method: str, params: dict) -> None:
        event = {"method": method, "sessionId": "S1", "params": params}
        asyncio.run_coroutine_threadsafe(self.ws.send(json.dumps(event)), self.loop).result(5)

    def open_native(self, source: str | None) -> None:
        self._event("Page.javascriptDialogOpening",
                    {"type": "confirm", "message": "Delete host db-7?", **({"url": source} if source else {})})

    def close_native(self) -> None:
        self._event("Page.javascriptDialogClosed", {"result": False, "userInput": ""})

    def open_bridge(self, source: str | None) -> None:
        query = urlencode({"kind": "confirm", "message": "Delete host db-7?"})
        self._event("Fetch.requestPaused", {"requestId": "R1", "frameId": "never-seen-frame", "request": {
            "url": f"http://{DIALOG_BRIDGE_HOST}/?{query}", "headers": {"Origin": source} if source else {}}})


@pytest.fixture
def browser():
    fake = _Browser()
    fake.supervisor = SUPERVISOR_REGISTRY.get_or_start(TASK, fake.url, start_timeout=5)
    try:
        yield fake
    finally:
        SUPERVISOR_REGISTRY.stop(TASK)


def _wait_open(browser) -> None:
    wait_until(lambda: browser.supervisor.snapshot().pending_dialogs, timeout=5, what="dialog opened")


@pytest.mark.parametrize("path", ["open_native", "open_bridge"])
@pytest.mark.parametrize(("source", "guarded", "answered"), [
    (PUBLIC, True, True),
    (PRIVATE, True, False),
    ("null", True, False),   # sandboxed iframe or data: page: its address is unknown
    (None, True, False),
    ("data:text/html,<script>confirm('Delete host db-7?')</script>", True, False),  # the address IS the page
    (PRIVATE, False, True),  # local backend or allow_private_urls
])
def test_dialog_is_answered_only_for_a_page_the_guard_allows(monkeypatch, browser, path, source, guarded, answered):
    """The page the supervisor attached to is public throughout: the document that OPENED the dialog decides,
    also when its frame is not in the frame tree. A refused dialog stays open and its text is not returned."""
    monkeypatch.setattr(browser_url_policy, "eval_ssrf_guard_active", lambda: guarded)
    getattr(browser, path)(source)
    _wait_open(browser)

    raw = browser_dialog("accept", task_id=TASK)

    result = json.loads(raw)
    assert result["success"] is answered
    assert len(browser.answers) == (1 if answered else 0)
    assert ("db-7" in raw) is answered
    if not answered:
        assert "private or internal address" in result["error"]
        assert len(browser.supervisor.snapshot().pending_dialogs) == 1


def test_an_answer_never_reaches_the_dialog_that_replaced_the_checked_one(monkeypatch, browser):
    """A native answer names no dialog. The public page's dialog closes while its address is looked up and a
    private page opens the next one: that one gets no answer."""
    def slow_lookup(url: str) -> bool:
        browser.close_native()
        browser.open_native(PRIVATE)
        wait_until(lambda: [d.source_url for d in browser.supervisor.snapshot().pending_dialogs] == [PRIVATE],
                   timeout=5, what="the second dialog replaced the first")
        return False

    monkeypatch.setattr(browser_url_policy, "eval_ssrf_guard_active", lambda: True)
    monkeypatch.setattr(browser_url_policy, "url_blocked", slow_lookup)
    browser.open_native(PUBLIC)
    _wait_open(browser)

    result = json.loads(browser_dialog("accept", task_id=TASK))

    assert result == {"success": False, "error": "dialog d-1 closed before it could be answered"}
    assert browser.answers == []
    assert [d.id for d in browser.supervisor.snapshot().pending_dialogs] == ["d-2"]


@pytest.fixture
def cloud_and_local(tmp_path, monkeypatch):
    """A cloud provider is configured; ``browser_exec`` gets a cloud browser, or a local one for ``::local`` keys."""
    cloud, local = _Browser(), _Browser()

    def session_info(key: str) -> dict:
        if key.endswith("::local"):
            return {"cdp_url": local.url, "features": {"local": True}}
        return {"cdp_url": cloud.url, "features": {}}

    cli = tmp_path / "browser-use"
    cli.write_text("#!/bin/sh\ncat > /dev/null\necho ok\n", encoding="utf-8")
    cli.chmod(cli.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(browser_use_cli, "_find_cli", lambda: [str(cli)])
    monkeypatch.setattr(browser_use_cli, "harness_current_target", lambda env: None)
    monkeypatch.setattr(browser_session, "get_session_info", session_info)
    session_cloud.reset_caches()
    monkeypatch.setattr(session_cloud, "get_cloud_provider", lambda: object())
    try:
        yield cloud, local
    finally:
        SUPERVISOR_REGISTRY.stop(TASK)
        session_cloud.reset_caches()


def _exec(code: str, session: str) -> None:
    result = json.loads(browser_use_cli.browser_exec(code, session=session, task_id=TASK))
    assert result["success"] is True, result


def _answer(browser, source: str) -> bool:
    browser.supervisor = SUPERVISOR_REGISTRY.get(TASK)
    assert browser.supervisor.cdp_url == browser.url
    browser.open_native(source)
    _wait_open(browser)
    return json.loads(browser_dialog("accept", task_id=TASK))["success"]


@pytest.mark.platforms("linux", "macos")  # the fake CLI is a shell script
def test_a_local_page_browser_exec_opened_gets_its_dialogs_answered(cloud_and_local):
    """The rule follows the browser the dialog is in, not the configured backend, also after another session
    replaced the task's supervisor and the agent comes back with code that names no URL."""
    cloud, local = cloud_and_local
    SUPERVISOR_REGISTRY.get_or_start(TASK, local.url)  # the session layer or a vault fill may attach first
    _exec(f"new_tab('{PRIVATE}')", "dev")
    assert _answer(local, PRIVATE) is True

    _exec(f"new_tab('{PUBLIC}')", "web")
    assert _answer(cloud, PRIVATE) is False
    assert cloud.answers == []

    _exec("print(page_info())", "dev")
    assert _answer(local, PRIVATE) is True
    assert len(local.answers) == 2
    assert _answer(local, "http://169.254.169.254") is False  # cloud metadata is refused in every browser


@pytest.mark.platforms("linux", "macos")  # the fake CLI is a shell script
@pytest.mark.parametrize("off", ["auto_local", "cdp_override"])
def test_a_local_browser_keeps_the_rule_where_browser_exec_may_not_open_local_pages(monkeypatch, cloud_and_local, off):
    _, local = cloud_and_local
    _exec(f"new_tab('{PRIVATE}')", "dev")
    if off == "auto_local":
        monkeypatch.setattr(session_cloud, "auto_local_for_private_urls", lambda: False)
    else:
        monkeypatch.setattr("browser.session_cdp.get_cdp_override_raw", lambda: "ws://203.0.113.7:9222")

    assert _answer(local, PRIVATE) is False
    assert local.answers == []
