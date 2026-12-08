"""CDPSupervisor on a browser where some page targets attach and then never answer.

A user's own Chrome/Brave (attached over ``BROWSER_CDP_URL`` / ``/browser connect``) has background
tabs that attach and then never answer ``Page.enable``. Waiting on one of them failed ``start()`` for
the whole session, which took ``browser_dialog`` and every ``browser_vault`` fill with it (#69331).
No real Chrome: ``_cdp`` is replaced by a scripted browser.
"""

from __future__ import annotations

import asyncio
import threading

import pytest
import websockets

from browser import supervisor as bs


class _Browser:
    """Scripted CDP endpoint. ``silent`` tabs attach and then answer nothing; ``held`` tabs answer
    only once the test sets ``release``. Every attach gets a fresh session id, as on a real browser."""

    def __init__(self, pages: list[tuple[str, str]], *, silent: tuple[str, ...] = (), held: tuple[str, ...] = ()):
        self.pages, self.silent, self.held = pages, silent, held
        self.release = asyncio.Event()
        self.attached: list[str] = []  # target ids, in attach order
        self.sessions: dict[str, str] = {}  # still-attached session id -> target id
        self.calls: list[tuple[str, str]] = []  # (target id, method) for every per-session command
        self.created = 0

    def target_of(self, session_id: str | None) -> str | None:
        return self.sessions.get(session_id or "")

    async def cdp(self, method, params=None, *, session_id=None, timeout=10.0):
        params = params or {}
        if method == "Target.getTargets":
            return {"result": {"targetInfos": [{"targetId": tid, "type": "page", "url": url}
                                               for tid, url in self.pages]}}
        if method == "Target.createTarget":
            self.created += 1
            self.pages.append((f"created-{self.created}", params["url"]))
            return {"result": {"targetId": f"created-{self.created}"}}
        if method == "Target.attachToTarget":
            self.attached.append(params["targetId"])
            sid = f"sid-{len(self.attached)}"
            self.sessions[sid] = params["targetId"]
            return {"result": {"sessionId": sid}}
        if method == "Target.detachFromTarget":
            self.sessions.pop(params["sessionId"], None)
            return {"result": {}}
        target = self.sessions.get(session_id or "")
        self.calls.append((target or "", method))
        if target in self.silent:
            raise TimeoutError
        if target in self.held:
            await self.release.wait()
        return {"result": {"result": {"value": True}}}


def _supervisor(monkeypatch, browser: _Browser) -> bs.CDPSupervisor:
    supervisor = bs.CDPSupervisor(task_id="silent-tabs", cdp_url="ws://127.0.0.1:9222")
    monkeypatch.setattr(supervisor, "_cdp", browser.cdp)
    return supervisor


@pytest.fixture
def supervisor_loop():
    """A running event loop on its own thread, as ``CDPSupervisor.start()`` provides."""
    loop = asyncio.new_event_loop()
    running = threading.Event()
    loop.call_soon(running.set)
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    assert running.wait(timeout=5)
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    loop.close()


def test_initial_attach_passes_over_tabs_that_never_answer(monkeypatch):
    browser = _Browser([("silent-a", "https://a.example/"), ("silent-b", "https://b.example/"),
                        ("live", "https://c.example/"), ("untouched", "https://d.example/")],
                       silent=("silent-a", "silent-b"))
    supervisor = _supervisor(monkeypatch, browser)

    asyncio.run(supervisor._attach_initial_page())

    assert browser.target_of(supervisor._page_session_id) == "live"
    # It stops at the first tab that answers, and lets go of every silent tab it tried on the way.
    assert browser.attached == ["silent-a", "silent-b", "live"]
    assert list(browser.sessions.values()) == ["live"]
    # A silent tab is asked one question; the tab that answers is not asked it twice.
    assert [m for t, m in browser.calls if t == "silent-a"] == ["Page.enable"]
    assert [m for t, m in browser.calls if t == "live"].count("Page.enable") == 1


def test_initial_attach_reports_a_browser_where_no_tab_answers(monkeypatch):
    browser = _Browser([("silent-a", "https://a.example/"), ("silent-b", "https://b.example/")],
                       silent=("silent-a", "silent-b"))
    supervisor = _supervisor(monkeypatch, browser)

    with pytest.raises(RuntimeError, match="answered"):
        asyncio.run(supervisor._attach_initial_page())

    assert supervisor._page_session_id is None
    assert browser.sessions == {}
    assert browser.created == 0, "an unanswering browser must not be handed a new tab"


def test_reconnects_open_no_tabs_and_leave_no_session_on_a_silent_tab(monkeypatch):
    """The supervisor attaches again after every dropped socket. Passing over silent tabs must not
    cost the owner a new tab per reconnect, nor leave sessions attached to the tabs it skipped."""
    browser = _Browser([("silent", "https://a.example/"), ("live", "https://b.example/")], silent=("silent",))
    supervisor = _supervisor(monkeypatch, browser)
    connections = 0
    attached_at_close: list[list[str]] = []

    class _Socket:
        async def close(self):  # a closed socket takes its sessions with it
            attached_at_close.append(sorted(browser.sessions.values()))
            browser.sessions.clear()

    async def connect(*_args, **_kwargs):
        nonlocal connections
        if connections == 3:
            supervisor._stop_requested = True
            raise ConnectionError("test over")
        connections += 1
        return _Socket()

    async def dropped_at_once():
        pass

    real_sleep = asyncio.sleep

    async def fast_sleep(_delay):
        await real_sleep(0)

    monkeypatch.setattr(websockets, "connect", connect)
    monkeypatch.setattr(supervisor, "_read_loop", dropped_at_once)
    monkeypatch.setattr(bs.asyncio, "sleep", fast_sleep)

    asyncio.run(asyncio.wait_for(supervisor._run(), timeout=5.0))

    assert browser.attached == ["silent", "live"] * 3
    assert browser.created == 0 and len(browser.pages) == 2
    assert attached_at_close == [["live"]] * 3


def test_a_browser_with_no_page_still_gets_one(monkeypatch):
    browser = _Browser([])
    supervisor = _supervisor(monkeypatch, browser)

    asyncio.run(supervisor._attach_initial_page())

    assert browser.created == 1 and browser.target_of(supervisor._page_session_id) == "created-1"


def test_focus_page_passes_over_a_silent_tab_on_the_same_site(monkeypatch, supervisor_loop):
    """Two tabs on the wanted origin, the owner's silent one listed first: the answering one wins."""
    browser = _Browser([("silent", "https://shop.example/account"), ("live", "https://shop.example/login")],
                       silent=("silent",))
    supervisor = _supervisor(monkeypatch, browser)
    supervisor._loop = supervisor_loop

    focused = supervisor.focus_page("https://shop.example")

    assert focused["ok"] is True and focused["url"] == "https://shop.example/login"
    assert browser.target_of(focused["session_id"]) == "live"
    assert list(browser.sessions.values()) == ["live"]


def test_focus_page_that_runs_out_of_time_leaves_the_previous_session(monkeypatch, supervisor_loop):
    """``focus_page`` promises the previous session stays on failure. A search that outlives the
    caller's wait must not switch the page session afterwards, nor keep its half-set-up tab attached."""
    browser = _Browser([("held", "https://shop.example/login")], held=("held",))
    supervisor = _supervisor(monkeypatch, browser)
    supervisor._loop = supervisor_loop
    supervisor._page_session_id = "sid-before"

    focused = supervisor.focus_page("https://shop.example", timeout=0.2)
    supervisor_loop.call_soon_threadsafe(browser.release.set)  # the tab answers, too late

    async def settle():
        others = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        await asyncio.gather(*others, return_exceptions=True)

    asyncio.run_coroutine_threadsafe(settle(), supervisor_loop).result(timeout=10)
    assert focused["ok"] is False
    assert supervisor._page_session_id == "sid-before"
    assert browser.attached == ["held"] and browser.sessions == {}


def test_focus_page_given_up_on_before_the_search_ran_does_not_switch_sessions(monkeypatch, supervisor_loop):
    """The supervisor loop is busy for longer than the caller waits. The search then runs to the end
    against a tab that answers at once, and still must not publish its session."""
    browser = _Browser([("live", "https://shop.example/login")])
    supervisor = _supervisor(monkeypatch, browser)
    supervisor._loop = supervisor_loop
    supervisor._page_session_id = "sid-before"
    busy = threading.Event()
    supervisor_loop.call_soon_threadsafe(busy.wait)

    focused = supervisor.focus_page("https://shop.example", timeout=0.05)
    busy.set()

    async def settle():
        others = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        await asyncio.gather(*others, return_exceptions=True)

    asyncio.run_coroutine_threadsafe(settle(), supervisor_loop).result(timeout=10)
    assert focused["ok"] is False
    assert supervisor._page_session_id == "sid-before"
    assert browser.sessions == {}
