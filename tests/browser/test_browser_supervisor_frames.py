"""``CDPSupervisor.attach_frame``: a frame id read from ``Page.getFrameTree`` on a tab the supervisor
never attached (the initial attach picks the FIRST page target) is discovered and routed (#179925)."""

from __future__ import annotations

import asyncio
import threading

import pytest

from browser.supervisor import CDPSupervisor, FrameInfo

_TWO_TABS = [
    {"targetId": "tab-1", "type": "page", "url": "https://first.test/"},
    {"targetId": "tab-2", "type": "page", "url": "https://second.test/"},
    {"targetId": "oopif-2", "type": "iframe", "url": "https://frame.test/"},
]
_TREES = {
    "S-tab-1": {"frame": {"id": "tab-1-top", "url": "https://first.test/"}},
    "S-tab-2": {"frame": {"id": "tab-2-top", "url": "https://second.test/"},
                "childFrames": [{"frame": {"id": "same-origin-2", "url": "https://second.test/inner"}}]},
    # Chromium's page frame tree SKIPS OOPIF children; the OOPIF's own tree names its page parent.
    "S-oopif-2": {"frame": {"id": "oopif-2", "parentId": "tab-2"}},
}


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    ready = threading.Event()
    loop.call_soon(ready.set)  # fires only once run_forever() is actually running
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    assert ready.wait(5), "supervisor loop never started"
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    loop.close()


def _supervisor(loop, calls, trees=_TREES, tabs=_TWO_TABS):
    """A started-looking supervisor whose CDP calls are answered from ``tabs``/``trees``."""
    supervisor = CDPSupervisor(task_id="two-tab", cdp_url="ws://127.0.0.1:9222/devtools/browser/x")

    async def cdp(method, params=None, *, session_id=None, timeout=None):
        calls.append((method, session_id or str((params or {}).get("sessionId") or "")))
        if method == "Target.getTargets":
            return {"result": {"targetInfos": tabs}}
        if method == "Target.attachToTarget":
            sid = f"S-{params['targetId']}"
            target = next(t for t in tabs if t.get("targetId") == params["targetId"])
            if target.get("type") == "iframe":  # real Chrome sends this event BEFORE the reply
                await supervisor._on_target_attached({"sessionId": sid, "targetInfo": {
                    "targetId": target["targetId"], "type": "iframe", "url": target["url"], "title": "Title"}})
            return {"result": {"sessionId": sid}}
        if method == "Page.getFrameTree":
            return {"result": {"frameTree": trees[session_id]}}
        return {"result": {}}

    async def quiet(*_args, **_kwargs):
        return None

    supervisor._loop = loop
    supervisor._cdp = cdp
    supervisor._cdp_quiet = quiet
    return supervisor


def test_oopif_frame_in_a_second_tab_is_attached_and_routed(loop):
    calls: list = []
    supervisor = _supervisor(loop, calls)

    frame = supervisor.attach_frame("oopif-2")

    assert frame is not None and frame["session_id"] == "S-oopif-2" and frame["is_oopif"] is True
    assert frame["page_target_id"] == "tab-2"  # from the OOPIF's own frame tree (page main frame id)
    with supervisor._state_lock:
        assert supervisor._frames["oopif-2"].cdp_session_id == "S-oopif-2"
        assert supervisor._frames["oopif-2"].page_target_id == "tab-2"
    assert supervisor._page_session_id is None  # routing into a second tab never moves the driven page


def test_reconnect_forgets_cached_frame_sessions(loop):
    """A cached frame keeps its metadata across a reconnect but loses the dead socket's session id,
    so routing re-attaches it instead of sending CDP calls into a closed session (#179925)."""
    supervisor = _supervisor(loop, [])
    with supervisor._state_lock:
        supervisor._frames["oopif-2"] = FrameInfo(frame_id="oopif-2", url="https://frame.test/",
                                                  origin="https://frame.test", parent_frame_id="tab-2-top",
                                                  is_oopif=True, cdp_session_id="S-dead")

    supervisor._reset_page_session()

    with supervisor._state_lock:
        cached = supervisor._frames["oopif-2"]
    assert cached.cdp_session_id is None
    assert (cached.parent_frame_id, cached.url, cached.origin) == ("tab-2-top", "https://frame.test/",
                                                                  "https://frame.test")


def test_oopif_reattach_keeps_the_cached_frames_metadata(loop):
    """Re-attaching a known OOPIF binds the new session but keeps parent/origin/url/name, so
    ``frame_tree.children`` still lists the iframe under its tab."""
    supervisor = _supervisor(loop, [])
    with supervisor._state_lock:  # tracked before the detach: an older URL, the same site
        supervisor._frames["oopif-2"] = FrameInfo("oopif-2", "https://frame.test/detached", "https://frame.test",
                                                  "tab-2-top", True, "S-dead", "pay")

    frame = supervisor.attach_frame("oopif-2")

    assert frame["session_id"] == "S-oopif-2"
    with supervisor._state_lock:
        cached = supervisor._frames["oopif-2"]
    assert (cached.parent_frame_id, cached.origin, cached.url, cached.name) == (
        "tab-2-top", "https://frame.test", "https://frame.test/", "pay")  # the fresh URL wins


def test_oopif_reattach_derives_the_origin_when_the_frame_moved(loop):
    """An iframe that navigated to another site while detached keeps parent/name but reports the new
    origin, never the one it had before the detach."""
    moved = [dict(target) for target in _TWO_TABS]
    next(t for t in moved if t.get("targetId") == "oopif-2")["url"] = "https://moved.test/inner"
    supervisor = _supervisor(loop, [], tabs=moved)
    with supervisor._state_lock:
        supervisor._frames["oopif-2"] = FrameInfo("oopif-2", "https://frame.test/", "https://frame.test",
                                                  "tab-2-top", True, "S-dead", "pay")

    frame = supervisor.attach_frame("oopif-2")

    assert (frame["origin"], frame["url"], frame["parent_frame_id"]) == (
        "https://moved.test", "https://moved.test/inner", "tab-2-top")


def test_a_failing_unrelated_page_probe_does_not_discard_the_oopif(loop):
    """Owner discovery must survive a closing/restricted tab: a local child frame is looked up in page
    trees, and one page raising must fall through to the page that owns it."""
    tabs = [{"targetId": "tab-1", "type": "page", "url": "https://first.test/"},
            {"targetId": "tab-2", "type": "page", "url": "https://second.test/"},
            {"targetId": "oopif-3", "type": "iframe", "url": "https://frame.test/"}]
    trees = {
        "S-tab-1": {"frame": {"id": "tab-1-top", "url": "https://first.test/"}},
        "S-tab-2": {"frame": {"id": "tab-2-top", "url": "https://second.test/"},
                    "childFrames": [{"frame": {"id": "local-in-tab2", "url": "https://second.test/inner"}}]},
        "S-oopif-3": {"frame": {"id": "oopif-3", "parentId": "local-in-tab2"}},
    }
    supervisor = _supervisor(loop, [], tabs=tabs, trees=trees)
    original = supervisor._cdp

    async def flaky(method, params=None, *, session_id=None, timeout=None):
        if method == "Page.getFrameTree" and session_id == "S-tab-1":
            raise RuntimeError("tab closed")  # an unrelated tab going away mid-discovery
        return await original(method, params, session_id=session_id, timeout=timeout)

    supervisor._cdp = flaky

    frame = supervisor.attach_frame("oopif-3")

    assert frame is not None and frame["session_id"] == "S-oopif-3"
    assert frame["page_target_id"] == "tab-2"  # tab-1's probe failed; tab-2 still owns the frame


def test_same_origin_frame_in_a_second_tab_is_found_without_a_session(loop):
    calls: list = []
    supervisor = _supervisor(loop, calls)

    frame = supervisor.attach_frame("same-origin-2")

    assert frame == {"frame_id": "same-origin-2", "url": "https://second.test/inner", "origin": "",
                     "is_oopif": False, "page_target_id": "tab-2"}
    assert supervisor._page_session_id is None
    assert supervisor._frames == {}
    # Both probes are released again, the matching one included: no page session moves.
    assert ("Target.detachFromTarget", "S-tab-1") in calls
    assert ("Target.detachFromTarget", "S-tab-2") in calls


def test_unknown_frame_reports_none(loop):
    supervisor = _supervisor(loop, [])

    assert supervisor.attach_frame("not-a-frame") is None
