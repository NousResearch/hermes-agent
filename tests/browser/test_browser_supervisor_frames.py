"""``CDPSupervisor.attach_frame``: a frame id read from ``Page.getFrameTree`` on a tab the supervisor
never attached (the initial attach picks the FIRST page target) is discovered and routed (#179925)."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass

import pytest

from browser.supervisor import CDPSupervisor, FrameInfo
from browser.supervisor_frames import FrameTrackingMixin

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
            await asyncio.sleep(0)  # a real socket reply yields: prove the ordering holds across it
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


def test_owner_walk_reuses_the_tracked_oopifs_live_session(loop):
    """Walking a nested OOPIF up to its page re-uses the session the supervisor already holds for the
    parent: a probe re-attach fires attached/detached and would blank the parent's origin."""
    tabs = [{"targetId": "tab-1", "type": "page", "url": "https://first.test/"},
            {"targetId": "tab-2", "type": "page", "url": "https://second.test/"},
            {"targetId": "oopif-parent", "type": "iframe", "url": "https://frame.test/"},
            {"targetId": "oopif-child", "type": "iframe", "url": "https://frame.test/nested"}]
    trees = {
        "S-tab-2": {"frame": {"id": "tab-2", "url": "https://second.test/"}},
        "S-oopif-parent": {"frame": {"id": "oopif-parent", "parentId": "tab-2"}},
        "S-oopif-child": {"frame": {"id": "oopif-child", "parentId": "oopif-parent"}},
    }
    calls: list = []
    supervisor = _supervisor(loop, calls, trees=trees, tabs=tabs)
    with supervisor._state_lock:  # the parent OOPIF is already routed on a live session
        supervisor._frames["oopif-parent"] = FrameInfo("oopif-parent", "https://frame.test/", "https://frame.test",
                                                       "tab-2", True, "S-oopif-parent", "op", "tab-2")

    child = supervisor.attach_frame("oopif-child")

    assert child is not None and child["page_target_id"] == "tab-2"
    with supervisor._state_lock:
        parent = supervisor._frames["oopif-parent"]
    assert (parent.cdp_session_id, parent.origin, parent.page_target_id) == (
        "S-oopif-parent", "https://frame.test", "tab-2")
    # Only the OOPIF under discovery was attached; the parent's live session was read, not re-probed.
    assert [c for c in calls if c[0] == "Target.attachToTarget"] == [("Target.attachToTarget", "")]


def test_child_oopif_under_a_second_tab_oopif_inherits_that_page(loop):
    """A nested OOPIF auto-attached under a second-tab OOPIF belongs to that tab: the frame holds its
    page before the domains that enable nested auto-attach are enabled on its session."""
    tabs = [{"targetId": "tab-1", "type": "page", "url": "https://first.test/"},
            {"targetId": "tab-2", "type": "page", "url": "https://second.test/"},
            {"targetId": "oopif-2", "type": "iframe", "url": "https://frame.test/"},
            {"targetId": "nested-2", "type": "iframe", "url": "https://frame.test/nested"}]
    trees = {
        "S-tab-1": {"frame": {"id": "tab-1-top", "url": "https://first.test/"}},
        "S-tab-2": {"frame": {"id": "tab-2-top", "url": "https://second.test/"}},
        "S-oopif-2": {"frame": {"id": "oopif-2", "parentId": "tab-2"}},
    }
    supervisor = _supervisor(loop, [], trees=trees, tabs=tabs)
    original = supervisor._cdp

    async def cdp(method, params=None, *, session_id=None, timeout=None):
        reply = await original(method, params, session_id=session_id, timeout=timeout)
        if method == "Target.setAutoAttach" and session_id == "S-oopif-2":
            # Chrome reports a nested OOPIF on the session it auto-attached under.
            await supervisor._on_target_attached({"sessionId": "S-nested-2", "targetInfo": {
                "targetId": "nested-2", "type": "iframe", "url": "https://frame.test/nested", "title": "Inner"}},
                "S-oopif-2")
        return reply

    supervisor._cdp = cdp
    asyncio.run_coroutine_threadsafe(supervisor._attach_initial_page(), loop).result(10)  # binds tab-1

    frame = supervisor.attach_frame("oopif-2")

    assert frame is not None and frame["page_target_id"] == "tab-2"
    with supervisor._state_lock:
        child = supervisor._frames["nested-2"]
    assert child.page_target_id == "tab-2"  # the tab it was attached under, never the initial tab-1
    # A page's main frame never arrives as Page.frameAttached: it first shows up as frameNavigated,
    # which must attribute it to the tab the session was established for.
    supervisor._on_frame_navigated({"frame": {"id": "tab-1-top", "url": "https://first.test/"}}, "S-tab-1")
    with supervisor._state_lock:
        top = supervisor._frames["tab-1-top"]
    assert top.page_target_id == "tab-1"


def test_focus_page_attributes_a_preexisting_oopif_to_the_focused_tab(loop):
    """focus_page enables auto-attach on the tab it attached, so the OOPIFs Chrome reports during that
    call must already resolve their page through the session it registered."""
    tabs = [{"targetId": "tab-1", "type": "page", "url": "https://first.test/"},
            {"targetId": "oopif-1", "type": "iframe", "url": "https://frame.test/"}]
    supervisor = _supervisor(loop, [], tabs=tabs)
    original = supervisor._cdp

    async def cdp(method, params=None, *, session_id=None, timeout=None):
        reply = await original(method, params, session_id=session_id, timeout=timeout)
        if method == "Target.setAutoAttach" and session_id == "S-tab-1":
            # Chrome reports the tab's pre-existing OOPIF on the session it auto-attached under.
            await supervisor._on_target_attached({"sessionId": "S-oopif-1", "targetInfo": {
                "targetId": "oopif-1", "type": "iframe", "url": "https://frame.test/"}}, "S-tab-1")
        return reply

    supervisor._cdp = cdp

    assert supervisor.focus_page("https://first.test")["ok"] is True
    with supervisor._state_lock:
        oopif = supervisor._frames["oopif-1"]
    assert oopif.page_target_id == "tab-1"

_CHAIN_TABS = [
    {"targetId": "tab-1", "type": "page", "url": "https://first.test/"},
    {"targetId": "tab-2", "type": "page", "url": "https://second.test/"},
    {"targetId": "outer-oopif", "type": "iframe", "url": "https://frame.test/", "parentId": "tab-2"},
    {"targetId": "inner-oopif", "type": "iframe", "url": "https://frame.test/nested", "parentId": "outer-oopif"},
]
_CHAIN_TREES = {
    "S-tab-1": {"frame": {"id": "tab-1", "url": "https://first.test/"}},
    "S-tab-2": {"frame": {"id": "tab-2", "url": "https://second.test/"}},
    "S-outer-oopif": {"frame": {"id": "outer-oopif", "parentId": "tab-2"}},
    # The local wrapper is only reachable through the outer OOPIF; the TargetInfo chain skips it.
    "S-inner-oopif": {"frame": {"id": "inner-oopif", "parentId": "local-wrap"}},
}


def test_target_info_parent_chain_resolves_the_tab_without_probing(loop):
    """``TargetInfo.parentId`` names the outer OOPIF (then the page) directly, skipping the frame in
    between: a nested OOPIF's owning tab resolves from the target list alone, with no probe."""
    calls: list = []
    supervisor = _supervisor(loop, calls, trees=_CHAIN_TREES, tabs=_CHAIN_TABS)

    frame = supervisor.attach_frame("inner-oopif")

    assert frame is not None and frame["page_target_id"] == "tab-2"
    with supervisor._state_lock:
        assert supervisor._frames["inner-oopif"].page_target_id == "tab-2"
    assert [c for c in calls if c[0] == "Page.getFrameTree"] == []
    assert [c for c in calls if c[0] == "Target.attachToTarget"] == [("Target.attachToTarget", "")]


def test_local_wrapper_inside_an_outer_oopif_still_resolves_the_tab(loop):
    """A same-process wrapper frame inside an outer OOPIF appears in no page's tree (and an endpoint that
    omits ``TargetInfo.parentId`` cannot shortcut it): the outer OOPIF's own tree names the wrapper, and
    the walk continues from that OOPIF up to its page instead of reporting the frame ownerless."""
    tabs = [{"targetId": "tab-1", "type": "page", "url": "https://first.test/"},
            {"targetId": "tab-2", "type": "page", "url": "https://second.test/"},
            {"targetId": "outer-oopif", "type": "iframe", "url": "https://frame.test/"},
            {"targetId": "inner-oopif", "type": "iframe", "url": "https://frame.test/nested"}]
    trees = {
        "S-tab-1": {"frame": {"id": "tab-1", "url": "https://first.test/"}},
        "S-tab-2": {"frame": {"id": "tab-2", "url": "https://second.test/"}},
        "S-outer-oopif": {"frame": {"id": "outer-oopif", "parentId": "tab-2"},
                          "childFrames": [{"frame": {"id": "local-wrap", "url": "https://frame.test/wrap"}}]},
        "S-inner-oopif": {"frame": {"id": "inner-oopif", "parentId": "local-wrap"}},
    }
    calls: list = []
    supervisor = _supervisor(loop, calls, trees=trees, tabs=tabs)

    frame = supervisor.attach_frame("inner-oopif")

    assert frame is not None and frame["page_target_id"] == "tab-2"
    with supervisor._state_lock:
        assert supervisor._frames["inner-oopif"].page_target_id == "tab-2"
    # The frame itself plus the two page probes and the outer OOPIF, each probe released again.
    assert len([c for c in calls if c[0] == "Target.attachToTarget"]) == 4
    assert sorted(c[1] for c in calls if c[0] == "Target.detachFromTarget") == [
        "S-outer-oopif", "S-tab-1", "S-tab-2"]


# Same-origin frames carry no dedicated CDP session: ``Page.frameAttached`` / ``Page.frameNavigated``
# events carry the EMITTING session id (the process that contains the frame), never the frame's own
# dedicated session. Only OOPIF targets get a routable session, recorded by ``_on_target_attached``.
# Stamping the emitting session on a same-origin iframe made ``browser_cdp(frame_id=...)`` take the
# OOPIF path and run the method in the TOP page's context while reporting the iframe's frame_id.


class _Stub(FrameTrackingMixin):
    """Minimal mixin host: no CDP connection, only the state the frame handlers touch."""

    def __init__(self):
        self._frames = {}
        self._documents = {}
        self._page_sessions = {}
        self._probing_targets = {}
        self._state_lock = threading.Lock()

    def snapshot(self):
        with self._state_lock:
            tree = self._build_frame_tree_locked()

        @dataclass(frozen=True)
        class _Snap:
            frame_tree: dict

        return _Snap(tree)


def _navigated(frame_id, url, origin, parent_id=None, name=""):
    frame = {"id": frame_id, "url": url, "securityOrigin": origin, "name": name}
    if parent_id:
        frame["parentId"] = parent_id
    return {"frame": frame}


def test_frame_attached_same_origin_has_no_session_id():
    sup = _Stub()
    sup._on_frame_navigated(_navigated("top", "https://a.test/", "https://a.test"), "page-sid")
    sup._on_frame_attached({"frameId": "f1", "parentFrameId": "top"}, "page-sid")
    assert sup._frames["f1"].cdp_session_id is None
    assert sup._frames["f1"].is_oopif is False


def test_frame_navigated_new_same_origin_has_no_session_id():
    sup = _Stub()
    sup._on_frame_navigated(_navigated("f2", "https://a.test/inner", "https://a.test", "top"), "page-sid")
    assert sup._frames["f2"].cdp_session_id is None


def test_oopif_session_id_survives_later_navigation():
    """A real OOPIF record (set by _on_target_attached) keeps its session id."""
    sup = _Stub()
    sup._frames["oof"] = FrameInfo("oof", "https://b.test/", "https://b.test", "top", True, "child-sid")
    sup._on_frame_navigated(_navigated("oof", "https://b.test/2", "https://b.test", "top"), "page-sid")
    assert sup._frames["oof"].cdp_session_id == "child-sid"
    assert sup._frames["oof"].is_oopif is True


def test_browser_cdp_same_origin_frame_fails_closed(monkeypatch):
    """End-to-end: browser_cdp(frame_id=...) must not route a same-origin
    iframe call to the emitting (top-page) session."""
    import tools.browser_cdp_tool as cdp_tool
    import browser.supervisor as supervisor_mod

    sup = _Stub()
    sup._on_frame_navigated(_navigated("top", "https://a.test/", "https://a.test"), "page-sid")
    sup._on_frame_attached({"frameId": "f1", "parentFrameId": "top"}, "page-sid")
    sup._on_frame_navigated(_navigated("f1", "https://a.test/inner", "https://a.test", "top"), "page-sid")

    monkeypatch.setattr(supervisor_mod.SUPERVISOR_REGISTRY, "get", lambda task_id, **kwargs: sup)

    out = cdp_tool._browser_cdp_via_supervisor(
        "default", "f1", "Runtime.evaluate", {"expression": "location.href"}, 5.0)
    assert "not an out-of-process iframe" in out
    assert "page-sid" not in out
