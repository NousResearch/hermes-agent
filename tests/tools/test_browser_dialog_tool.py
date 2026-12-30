"""``browser_dialog`` keeps the private-page rule ``browser_cdp`` applies to ``Page.handleJavaScriptDialog``.

A real ``CDPSupervisor`` talks to a local WebSocket server that sends the events Chromium sends when a
dialog opens; the test reads which answers reach the browser.
"""

from __future__ import annotations

import asyncio
import json
import threading
from urllib.parse import urlencode

import pytest
from websockets.asyncio.server import serve

from browser.supervisor import SUPERVISOR_REGISTRY
from browser.supervisor_dialogs import DIALOG_BRIDGE_HOST
from tests.waiting import wait_until
from tools import browser_url_policy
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
