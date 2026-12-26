"""Tests for cross-platform browser screen JSON-RPC methods (``tui_gateway/methods_browser_screen.py``)."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest
from websockets.sync.server import serve

from browser import screen as browser_screen, screen_input, screen_lease
from hermes_cli.dashboard_auth import ws_tickets
from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override


class _FakeCDPServer:
    """Minimal CDP WebSocket server implementing Target.*, Page.*, Input.*, Runtime.*, Emulation.*."""

    def __init__(self, targets: list[dict] | None = None) -> None:
        self.targets = targets or [
            {"targetId": "T1", "type": "page", "url": "https://example.com/login", "title": "Sign In"},
        ]
        self.calls: list[tuple[str, dict]] = []
        self.focused_field: str | None = "password"
        self.trigger_navigation_on_call: str | None = None
        self.trigger_dialog_on_call: str | None = None
        self._server = serve(self._handle, "127.0.0.1", 0)
        self.port = self._server.socket.getsockname()[1]
        self.url = f"ws://127.0.0.1:{self.port}/devtools/browser/fake"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def _handle(self, conn) -> None:
        def _get_targets(mid, _params, _sid):
            conn.send(json.dumps({"id": mid, "result": {"targetInfos": self.targets}}))

        def _attach(mid, params, _sid):
            tid = params.get("targetId")
            if not any(t["targetId"] == tid for t in self.targets):
                conn.send(json.dumps({"id": mid, "error": {"code": -32000, "message": "No target"}}))
            else:
                conn.send(json.dumps({"id": mid, "result": {"sessionId": f"sid-{tid}"}}))

        def _target_info(mid, params, _sid):
            tid = params.get("targetId")
            found = next((t for t in self.targets if t["targetId"] == tid), {})
            conn.send(json.dumps({"id": mid, "result": {"targetInfo": found}}))

        def _eval(mid, _params, _sid):
            conn.send(json.dumps({"id": mid, "result": {"result": {"type": "string", "value": self.focused_field}}}))

        dispatch = {
            "Target.getTargets": _get_targets,
            "Target.attachToTarget": _attach,
            "Target.getTargetInfo": _target_info,
            "Runtime.evaluate": _eval,
        }
        for raw in conn:
            msg = json.loads(raw)
            mid, method = msg["id"], msg["method"]
            params, sid = msg.get("params") or {}, msg.get("sessionId")
            self.calls.append((method, params))
            if handler := dispatch.get(method):
                handler(mid, params, sid)
                continue
            if self.trigger_navigation_on_call == method and sid and (
                method != "Input.dispatchMouseEvent" or params.get("type") == "mouseReleased"
            ):
                conn.send(json.dumps({
                    "method": "Page.frameNavigated",
                    "sessionId": sid,
                    "params": {"frame": {"id": "F1", "url": "https://example.com/home"}},
                }))
            if self.trigger_dialog_on_call == method and sid:
                conn.send(json.dumps({
                    "method": "Page.javascriptDialogOpening",
                    "sessionId": sid,
                    "params": {"message": "Confirm?"},
                }))
            conn.send(json.dumps({"id": mid, "result": {}}))

    def stop(self) -> None:
        screen_input.close_target_sessions(self.url)
        self._server.shutdown()


class _Peer:
    def __init__(self, ws=None):
        import queue

        self.ws = ws
        self._replies: queue.Queue[dict] = queue.Queue()

    def write(self, obj):
        if isinstance(obj, dict) and obj.get("id") is not None:
            self._replies.put(obj)
        return True


@pytest.fixture
def fake_cdp():
    srv = _FakeCDPServer()
    yield srv
    srv.stop()


def _ep(cdp_url: str, *, owner: str = "sess-1", driven: str = "T1") -> browser_screen.BrowserEndpoint:
    return browser_screen.BrowserEndpoint(
        cdp_url=cdp_url,
        backend="local",
        resizable=True,
        owner_task_ids=frozenset({owner}),
        owned_target_ids=frozenset({driven}),
        driven_target_ids=frozenset({driven}),
        session_by_target={driven: owner},
        fallback_session_id=owner,
    )


def _rpc(server, peer, method: str, params: dict) -> dict:
    ans = server.dispatch({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, peer)
    if ans is not None:
        return ans
    return peer._replies.get(timeout=10.0)


def test_tabs_observe_control_and_viewer_id_isolation(tmp_path, monkeypatch, fake_cdp):
    from tui_gateway import server

    tok = set_hermes_home_override(tmp_path)
    broadcasts: list[tuple[str, dict]] = []
    monkeypatch.setattr(server, "_broadcast_global_event", lambda ev, payload=None, **_kw: broadcasts.append((ev, payload)))
    monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None: [_ep(fake_cdp.url)])
    ws_tickets._reset_for_tests()
    try:
        peer_a, peer_b = _Peer(), _Peer()

        # Idle browser.tabs poll when no browser is running must NOT stamp observer grace.
        monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None: [])
        empty = _rpc(server, peer_a, "browser.tabs", {"session_id": "sess-1"})["result"]
        assert empty["running"] is False
        assert empty["tabs"] == []
        assert not browser_screen.has_pending_observer(str(tmp_path))

        monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None: [_ep(fake_cdp.url)])
        listed = _rpc(server, peer_a, "browser.tabs", {"session_id": "sess-1"})["result"]
        assert listed["running"] is True
        assert len(listed["tabs"]) == 1
        assert listed["tabs"][0]["target_id"] == "T1"
        assert listed["tabs"][0]["owned"] is True
        assert listed["tabs"][0]["driven"] is True
        assert listed["tabs"][0]["resizable"] is True
        assert not browser_screen.has_pending_observer(str(tmp_path))
        # Raw cdp_url must never leak to clients.
        assert "cdp_url" not in listed["tabs"][0]
        assert fake_cdp.url not in json.dumps(listed)

        # Observe mints a server-side viewer_id; client-supplied unknown id is ignored.
        browser_screen.clear_observer_interest(str(tmp_path))
        obs = _rpc(server, peer_a, "browser.observe", {"target_id": "T1", "viewer_id": "forged"})["result"]
        assert browser_screen.has_pending_observer(str(tmp_path))
        vid_a = obs["viewer_id"]
        assert vid_a != "forged" and len(vid_a) >= 16
        assert obs["path"] == "/api/browser/ws"
        ticket_info = ws_tickets.consume_ticket(obs["ticket"])
        assert ticket_info["provider"] == "browser-screen"
        assert ticket_info["viewer_id"] == vid_a
        assert ticket_info["target_id"] == "T1"

        # Same connection can reuse its own viewer_id; another connection cannot steal it.
        obs_again = _rpc(server, peer_a, "browser.observe", {"target_id": "T1", "viewer_id": vid_a})["result"]
        assert obs_again["viewer_id"] == vid_a
        obs_b = _rpc(server, peer_b, "browser.observe", {"target_id": "T1", "viewer_id": vid_a})["result"]
        assert obs_b["viewer_id"] != vid_a

        # Peer B cannot acquire using peer A's viewer_id.
        stolen = _rpc(server, peer_b, "browser.control.acquire", {"viewer_id": vid_a})
        assert stolen["error"]["data"]["code"] == "viewer_mismatch"

        # Peer A acquires control; broadcast redacts viewer_id.
        acq = _rpc(server, peer_a, "browser.control.acquire", {"viewer_id": vid_a, "target_id": "T1"})["result"]
        assert acq["by_you"] is True
        assert acq["lease"]["holder"] == "human"
        assert acq["lease"]["viewer_id"] is None
        assert acq["lease"]["viewer_hash"]
        assert any(ev == "browser.lease" and p["lease"]["viewer_id"] is None for ev, p in broadcasts)

        # Bare release without force is refused while human holds.
        refused = _rpc(server, peer_b, "browser.control.release", {})
        assert refused["error"]["data"]["code"] == "viewer_mismatch"

        # Peer B's input is refused (not holder).
        denied = _rpc(
            server,
            peer_b,
            "browser.input",
            {"target_id": "T1", "viewer_id": obs_b["viewer_id"], "events": [{"kind": "click", "x": 10, "y": 20}]},
        )
        assert denied["error"]["data"]["code"] == "not_holder"

        # Peer A's input succeeds and checks focused field.
        inp = _rpc(
            server,
            peer_a,
            "browser.input",
            {
                "target_id": "T1",
                "viewer_id": vid_a,
                "check_focus": True,
                "events": [
                    {"kind": "click", "x": 42, "y": 84},
                    {"kind": "text", "text": "hello"},
                    {"kind": "key", "key": "Shift+Tab"},
                    {"kind": "wheel", "x": 42, "y": 84, "delta_x": 0, "delta_y": 120},
                    {"kind": "mouse", "action": "down", "x": 10, "y": 10, "t": 0},
                    {"kind": "mouse", "action": "move", "x": 50, "y": 10, "t": 5},
                    {"kind": "mouse", "action": "up", "x": 50, "y": 10, "t": 10},
                ],
            },
        )["result"]
        assert inp["sent"] == 7
        assert inp["focus_read"] is True
        assert inp["focused_field"] == "password"
        methods_seen = [m for m, _ in fake_cdp.calls]
        assert "Input.dispatchMouseEvent" in methods_seen
        assert "Input.insertText" in methods_seen
        assert "Input.dispatchKeyEvent" in methods_seen

        # Actions: resize, reload, focused_field.
        resized = _rpc(server, peer_a, "browser.action", {"target_id": "T1", "viewer_id": vid_a, "action": "resize", "width": 800, "height": 600})["result"]
        assert resized["width"] == 800 and resized["height"] == 600
        reloaded = _rpc(server, peer_a, "browser.action", {"target_id": "T1", "viewer_id": vid_a, "action": "reload"})["result"]
        assert reloaded["ok"] is True

        # Disconnecting peer A releases its lease and restores viewport override off-loop.
        server.unregister_live_transport(peer_a)
        for _ in range(100):
            if not screen_lease.human_holds() and any(m == "Emulation.clearDeviceMetricsOverride" for m, _ in fake_cdp.calls):
                break
            threading.Event().wait(0.02)
        assert not screen_lease.human_holds()
        assert any(m == "Emulation.clearDeviceMetricsOverride" for m, _ in fake_cdp.calls)
    finally:
        ws_tickets._reset_for_tests()
        reset_hermes_home_override(tok)


def test_input_stops_batch_on_navigation_and_reload_rejects_non_http(tmp_path, monkeypatch):
    from tui_gateway import server

    srv = _FakeCDPServer(targets=[
        {"targetId": "T1", "type": "page", "url": "chrome://settings", "title": "Settings"},
    ])
    srv.trigger_navigation_on_call = "Input.dispatchMouseEvent"
    tok = set_hermes_home_override(tmp_path)
    monkeypatch.setattr(server, "_broadcast_global_event", lambda *a, **k: None)
    monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None: [_ep(srv.url)])
    try:
        peer = _Peer()
        vid = _rpc(server, peer, "browser.control.acquire", {"target_id": "T1"})["result"]["viewer_id"]
        res = _rpc(
            server,
            peer,
            "browser.input",
            {
                "target_id": "T1",
                "viewer_id": vid,
                "events": [
                    {"kind": "click", "x": 10, "y": 10},
                    {"kind": "text", "text": "must-not-send"},
                ],
            },
        )["result"]
        assert res["sent"] == 1
        assert res["navigated"] is True
        assert not any(m == "Input.insertText" for m, _ in srv.calls)

        bad_reload = _rpc(server, peer, "browser.action", {"target_id": "T1", "viewer_id": vid, "action": "reload"})
        assert "error" in bad_reload
        assert "http" in bad_reload["error"]["message"].lower()
    finally:
        srv.stop()
        reset_hermes_home_override(tok)


def test_browser_tabs_respects_profile_scope(tmp_path, monkeypatch):
    from tui_gateway import server

    home_a = tmp_path / "a"
    home_b = tmp_path / "b"
    home_a.mkdir()
    home_b.mkdir()
    srv_a = _FakeCDPServer([{"targetId": "TA", "type": "page", "url": "https://a.test/", "title": "A"}])
    srv_b = _FakeCDPServer([{"targetId": "TB", "type": "page", "url": "https://b.test/", "title": "B"}])
    key_b = hermes_home_key(home_b)
    monkeypatch.setattr(server, "_profile_home", lambda name: str(home_b) if name == "research" else str(home_a))
    monkeypatch.setattr(
        browser_screen,
        "discover_profile_endpoints",
        lambda home_key=None: [_ep(srv_b.url, driven="TB")] if hermes_home_key(home_key) == key_b else [_ep(srv_a.url, driven="TA")],
    )
    tok = set_hermes_home_override(home_a)
    try:
        peer = _Peer()
        tabs_a = _rpc(server, peer, "browser.tabs", {"profile": "default"})["result"]["tabs"]
        tabs_b = _rpc(server, peer, "browser.tabs", {"profile": "research"})["result"]["tabs"]
        assert [t["target_id"] for t in tabs_a] == ["TA"]
        assert [t["target_id"] for t in tabs_b] == ["TB"]
    finally:
        srv_a.stop()
        srv_b.stop()
        reset_hermes_home_override(tok)


def test_privacy_redaction_positive_ownership_and_epoch_fenced_input(tmp_path, monkeypatch):
    from tui_gateway import server

    srv = _FakeCDPServer([
        {"targetId": "T1", "type": "page", "url": "https://secret.test/oauth?code=123", "title": "Private Login"},
        {"targetId": "T2", "type": "page", "url": "https://other.test/", "title": "Session B Tab"},
        {"targetId": "T3", "type": "page", "url": "https://preexisting.test/", "title": "Unassigned"},
    ])
    ep = browser_screen.BrowserEndpoint(
        cdp_url=srv.url,
        backend="local",
        resizable=False,
        owner_task_ids=frozenset({"sess-A", "sess-B"}),
        owned_target_ids=frozenset({"T1", "T2"}),
        driven_target_ids=frozenset({"T1"}),
        session_by_target={"T1": "sess-A", "T2": "sess-B"},
        fallback_session_id="sess-A",
    )
    tok = set_hermes_home_override(tmp_path)
    monkeypatch.setattr(server, "_broadcast_global_event", lambda *a, **k: None)
    monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None: [ep])
    try:
        peer_a = _Peer()
        peer_b = _Peer()

        # Positive per-target attribution: session A sees ONLY T1 under only_owned=True.
        owned_a = _rpc(server, peer_a, "browser.tabs", {"session_id": "sess-A", "only_owned": True})["result"]["tabs"]
        assert [t["target_id"] for t in owned_a] == ["T1"]

        # Peer A acquires control -> Peer B's browser.tabs & browser.observe redact URLs and titles.
        vid_a = _rpc(server, peer_a, "browser.control.acquire", {"target_id": "T1"})["result"]["viewer_id"]
        holder_tabs = _rpc(server, peer_a, "browser.tabs", {"viewer_id": vid_a})["result"]["tabs"]
        assert holder_tabs[0]["url"] == "https://secret.test/oauth?code=123"
        assert holder_tabs[0]["title"] == "Private Login"

        non_holder_tabs = _rpc(server, peer_b, "browser.tabs", {})["result"]["tabs"]
        assert all(t["url"] == "" and t["title"] == "" for t in non_holder_tabs)

        non_holder_obs = _rpc(server, peer_b, "browser.observe", {"target_id": "T1"})["result"]
        assert non_holder_obs["tab"]["url"] == "" and non_holder_obs["tab"]["title"] == ""

        # Non-resizable target rejects resize server-side.
        bad_resize = _rpc(
            server,
            peer_a,
            "browser.action",
            {"target_id": "T1", "viewer_id": vid_a, "action": "resize", "width": 800, "height": 600},
        )
        assert "error" in bad_resize
        assert "resized" in bad_resize["error"]["message"].lower()

        # If peer B takes control mid-flight before peer A's input runs, peer A gets not_holder.
        _rpc(server, peer_b, "browser.control.acquire", {"target_id": "T1"})
        stale_input = _rpc(
            server,
            peer_a,
            "browser.input",
            {"target_id": "T1", "viewer_id": vid_a, "events": [{"kind": "text", "text": "late"}]},
        )
        assert stale_input["error"]["data"]["code"] == "not_holder"
    finally:
        srv.stop()
        ws_tickets._reset_for_tests()
        reset_hermes_home_override(tok)


def test_cdp_token_redacted_in_rpc_errors(tmp_path, monkeypatch):
    from tui_gateway import server

    token_seg = "super-secret-cdp-token-1234567890abcdef"
    secret_url = f"ws://127.0.0.1:9222/{token_seg}/devtools/browser"
    tok = set_hermes_home_override(tmp_path)
    monkeypatch.setattr(server, "_broadcast_global_event", lambda *a, **k: None)
    monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None: [_ep(secret_url)])
    monkeypatch.setattr(
        browser_screen,
        "resolve_target",
        lambda tid, home_key=None: (_ep(secret_url), {"target_id": tid, "url": "https://a.test/", "title": "A", "resizable": True, "backend": "local"}),
    )
    monkeypatch.setattr(
        "browser.screen_input.dispatch_input",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError(f"boom at {secret_url}")),
    )
    try:
        peer = _Peer()
        vid = _rpc(server, peer, "browser.control.acquire", {"target_id": "T1"})["result"]["viewer_id"]
        err = _rpc(server, peer, "browser.input", {"target_id": "T1", "viewer_id": vid, "events": [{"kind": "text", "text": "x"}]})
        assert "error" in err
        assert token_seg not in err["error"]["message"]
    finally:
        reset_hermes_home_override(tok)


def test_observe_refuses_mint_when_credential_rotates_during_target_resolution(tmp_path, monkeypatch):
    import asyncio

    from hermes_cli import browser_credential, web_session_sockets
    from tui_gateway import server

    tok = set_hermes_home_override(tmp_path)
    monkeypatch.setattr(server, "_broadcast_global_event", lambda *a, **k: None)

    class _DummyWS:
        async def close(self, code=1000, reason=""):
            return

    ws = _DummyWS()

    async def _track():
        browser_credential.rotate("a" * 43)
        web_session_sockets.track(ws, browser_credential.generation())

    asyncio.run(_track())

    def _rotate_during_resolve(tid, home_key=None):
        browser_credential.rotate("c" * 43)  # clears _live while resolve_target is in flight
        return _ep("ws://127.0.0.1:9222/browser"), {
            "target_id": tid,
            "url": "https://a.test/",
            "title": "A",
            "resizable": True,
            "backend": "local",
        }

    monkeypatch.setattr(browser_screen, "resolve_target", _rotate_during_resolve)
    try:
        peer = _Peer(ws=ws)
        res = _rpc(server, peer, "browser.observe", {"target_id": "T1"})
        assert "error" in res
        assert res["error"]["data"]["code"] == "signed_out"
    finally:
        ws_tickets._reset_for_tests()
        reset_hermes_home_override(tok)


def test_lease_broadcast_respects_native_auth_identity_profile_scope(tmp_path, monkeypatch):
    from tui_gateway import methods_browser_screen, server

    home_a = tmp_path / "a"
    home_b = tmp_path / "b"
    home_a.mkdir()
    home_b.mkdir()
    # Real SessionAuthority stores the absolute profile home in `authority.profile_id`.
    scoped_authority = SimpleNamespace(
        ws=SimpleNamespace(scope={"hermes.session_authority": SimpleNamespace(profile_id=str(home_b))}),
        auth_identity={"profile_scope": "profile", "profile_id": str(home_b)},
    )
    scoped_abs_only = SimpleNamespace(
        ws=SimpleNamespace(scope={}),
        auth_identity={"profile_scope": "profile", "profile_id": str(home_b)},
    )
    scoped_invalid = SimpleNamespace(
        ws=SimpleNamespace(scope={}),
        auth_identity={"profile_scope": "profile", "profile_id": "../invalid/profile"},
    )
    unscoped = SimpleNamespace(ws=SimpleNamespace(scope={}), auth_identity={"profile_scope": "all"})
    assert methods_browser_screen._transport_scoped_profile_key(scoped_authority) == hermes_home_key(home_b)
    assert methods_browser_screen._transport_scoped_profile_key(scoped_abs_only) == hermes_home_key(home_b)
    # Invalid / unresolvable profile-scoped connection must fail closed with "".
    assert methods_browser_screen._transport_scoped_profile_key(scoped_invalid) == ""
    assert methods_browser_screen._transport_scoped_profile_key(unscoped) is None

    # End-to-end atomic snapshot broadcast: profile B registered right before broadcast never gets profile A's lease.
    class _RecordingTransport:
        def __init__(self, *, ws, auth_identity):
            self.ws = ws
            self.auth_identity = auth_identity
            self.frames: list[dict] = []

        def write(self, frame: dict) -> None:
            self.frames.append(frame)

    t_a = _RecordingTransport(
        ws=SimpleNamespace(scope={"hermes.session_authority": SimpleNamespace(profile_id=str(home_a))}),
        auth_identity={"profile_scope": "profile", "profile_id": str(home_a)},
    )
    t_b = _RecordingTransport(
        ws=SimpleNamespace(scope={"hermes.session_authority": SimpleNamespace(profile_id=str(home_b))}),
        auth_identity={"profile_scope": "profile", "profile_id": str(home_b)},
    )
    t_all = _RecordingTransport(ws=SimpleNamespace(scope={}), auth_identity={"profile_scope": "all"})
    server.register_live_transport(t_a)
    server.register_live_transport(t_b)
    server.register_live_transport(t_all)
    try:
        server._install_browser_lease_listener()
        screen_lease.acquire("v-a", profile_key=str(home_a))
        assert len(t_a.frames) == 1
        assert len(t_all.frames) == 1
        assert t_b.frames == []
        assert t_a.frames[0]["params"]["type"] == "browser.lease"
    finally:
        screen_lease.release("v-a", profile_key=str(home_a))
        server.unregister_live_transport(t_a)
        server.unregister_live_transport(t_b)
        server.unregister_live_transport(t_all)


def test_unweakable_transport_isolation_disconnect_race_and_endpoint_cache(tmp_path, monkeypatch):
    """Verify: (1) slotted unweakrefable transports stay isolated and release leases on disconnect,
    (2) disconnect racing browser.control.acquire releases the lease immediately, and
    (3) browser.input reuses the endpoint cached by browser.observe without re-running resolve_target."""
    from tests.waiting import wait_until
    from tui_gateway import methods_browser_screen, server

    class _SlottedPeer:
        __slots__ = ("name",)

        def __init__(self, name: str) -> None:
            self.name = name

    tok = set_hermes_home_override(tmp_path)
    monkeypatch.setattr(server, "_broadcast_global_event", lambda *a, **k: None)
    try:
        # 1. Unweakrefable transports do not share viewer_ids and release leases on disconnect.
        p1, p2 = _SlottedPeer("one"), _SlottedPeer("two")
        vid1 = _rpc(server, p1, "browser.control.acquire", {"target_id": "T1"})["result"]["viewer_id"]
        assert screen_lease.get().holder == screen_lease.HUMAN
        foreign_err = _rpc(server, p2, "browser.control.release", {"viewer_id": vid1})
        assert foreign_err["error"]["data"]["code"] == "viewer_mismatch"
        methods_browser_screen.release_browser_screen_for_transport(p1)
        wait_until(lambda: screen_lease.get().holder == screen_lease.AGENT)
        assert screen_lease.get().holder == screen_lease.AGENT

        # 2. Disconnect racing acquire releases the lease for BOTH weakrefable and slotted transports.
        for racer in (_Peer(), _SlottedPeer("racer")):
            real_acquire = screen_lease.acquire

            def _acquire_with_midflight_disconnect(*args, _r=racer, _real=real_acquire, **kwargs):
                lease = _real(*args, **kwargs)
                methods_browser_screen.release_browser_screen_for_transport(_r)
                return lease

            monkeypatch.setattr(screen_lease, "acquire", _acquire_with_midflight_disconnect)
            res = _rpc(server, racer, "browser.control.acquire", {"target_id": "T1"})
            assert "error" in res
            assert screen_lease.get().holder == screen_lease.AGENT
            monkeypatch.setattr(screen_lease, "acquire", real_acquire)

        # 3. browser.input reuses the endpoint cached by browser.observe while still discovered,
        # and evicts it once detached from profile discovery.
        resolve_calls = {"n": 0}
        ep = _ep("ws://127.0.0.1:9222/browser")
        active_eps = [ep]

        def _counting_resolve(tid, home_key=None):
            resolve_calls["n"] += 1
            if not active_eps:
                return None
            return ep, {"target_id": tid, "url": "https://a.test/", "title": "A", "resizable": True, "backend": "local"}

        monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None: list(active_eps))
        monkeypatch.setattr(browser_screen, "resolve_target", _counting_resolve)
        monkeypatch.setattr("browser.screen_input.dispatch_input", lambda *a, **k: {"sent": 1})
        peer = _Peer()
        obs = _rpc(server, peer, "browser.observe", {"target_id": "T-cache"})["result"]
        assert resolve_calls["n"] == 1
        _rpc(server, peer, "browser.control.acquire", {"viewer_id": obs["viewer_id"], "target_id": "T-cache"})
        inp = _rpc(
            server,
            peer,
            "browser.input",
            {"viewer_id": obs["viewer_id"], "target_id": "T-cache", "events": [{"kind": "text", "text": "a"}]},
        )
        assert inp["result"]["sent"] == 1
        assert resolve_calls["n"] == 1
        # Once detached from profile discovery, cached endpoint is evicted and input fails closed.
        active_eps.clear()
        detached = _rpc(
            server,
            peer,
            "browser.input",
            {"viewer_id": obs["viewer_id"], "target_id": "T-cache", "events": [{"kind": "text", "text": "b"}]},
        )
        assert detached["error"]["data"]["code"] == "tab_not_found"
        screen_lease.release(obs["viewer_id"])
    finally:
        reset_hermes_home_override(tok)


def test_observe_accepts_current_native_login_and_rejects_revoked(tmp_path, monkeypatch):
    """browser.observe must use webapp_sign_in.is_current so native:<id> logins are accepted and revocations rejected."""
    from hermes_cli import webapp_sign_in
    from hermes_cli.web_session_sockets import original_admission_of
    from tui_gateway import server

    tok = set_hermes_home_override(tmp_path)
    monkeypatch.setattr(server, "_broadcast_global_event", lambda *a, **k: None)
    ep = _ep("ws://127.0.0.1:9222/browser")
    monkeypatch.setattr(
        browser_screen,
        "resolve_target",
        lambda tid, home_key=None: (ep, {"target_id": tid, "url": "https://a.test/", "title": "A", "resizable": True, "backend": "local"}),
    )
    try:
        native_binding = "native:deadbeef01234567"
        active = {"ok": True}
        monkeypatch.setattr(webapp_sign_in, "is_current", lambda b: active["ok"] and b == native_binding)
        monkeypatch.setattr("hermes_cli.web_session_sockets.original_admission_of", lambda _ws: native_binding)
        _ = original_admission_of
        peer = _Peer()
        peer.ws = object()
        ok = _rpc(server, peer, "browser.observe", {"target_id": "T-native"})
        assert "result" in ok and ok["result"]["ticket"]
        active["ok"] = False
        revoked = _rpc(server, peer, "browser.observe", {"target_id": "T-native"})
        assert revoked["error"]["data"]["code"] == "signed_out"
    finally:
        reset_hermes_home_override(tok)


def test_unexpected_ws_drop_keeps_lease_and_reconnect_resumes(tmp_path, monkeypatch):
    """An unexpected /api/ws drop (code 1006) must NOT release a human browser lease; the agent
    stays fenced and a reconnecting client can resume via browser.control.acquire, whereas a clean
    1000 close releases immediately."""
    from tests.waiting import wait_until
    from tui_gateway import server

    tok = set_hermes_home_override(tmp_path)
    monkeypatch.setattr(server, "_broadcast_global_event", lambda *a, **k: None)
    try:
        peer1 = _Peer(ws=object())
        acq1 = _rpc(server, peer1, "browser.control.acquire", {"target_id": "T1"})["result"]
        assert acq1["by_you"] is True
        # Unexpected drop (1006) keeps the human lease intact and agent fenced.
        server.unregister_live_transport(peer1, close_code=1006)
        assert screen_lease.human_holds() is True
        with pytest.raises(screen_lease.HumanHasControl):
            screen_lease.assert_agent_may_act()

        # Reconnecting client acquires fresh viewer_id and resumes control cleanly.
        peer2 = _Peer(ws=object())
        acq2 = _rpc(server, peer2, "browser.control.acquire", {"target_id": "T1"})["result"]
        assert acq2["by_you"] is True
        assert acq2["viewer_id"] != acq1["viewer_id"]

        # Clean close (1000) releases the lease off-loop.
        server.unregister_live_transport(peer2, close_code=1000)
        wait_until(lambda: not screen_lease.human_holds(), timeout=3.0)
        assert screen_lease.human_holds() is False
    finally:
        reset_hermes_home_override(tok)


def test_watching_one_endpoint_does_not_keep_unrelated_cloud_session_alive(tmp_path, monkeypatch):
    """Watching a local browser tab must not prevent cleanup of an unrelated cloud session, and
    polling browser.tabs must not extend the observer grace window."""
    from browser import session as browser_session
    from hermes_constants import hermes_home_key
    from tui_gateway import server

    tok = set_hermes_home_override(tmp_path)
    monkeypatch.setattr(server, "_broadcast_global_event", lambda *a, **k: None)
    local_ep = _ep("ws://127.0.0.1:9222/local", owner="local-task", driven="T-local")
    monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None: [local_ep])
    home_key = hermes_home_key(tmp_path)
    stream_tok = browser_screen.register_viewer(home_key, "s-local", cdp_url="ws://127.0.0.1:9222/local")
    try:
        local_info = {"features": {"local": True}, "cdp_url": "ws://127.0.0.1:9222/local"}
        cloud_info = {"features": {"local": False}, "cdp_url": "wss://cloud.example/sess-2", "owned_targets": {"T-cloud"}}
        assert browser_session.human_holds_shared_browser(local_info) is True
        assert browser_session.human_holds_shared_browser(cloud_info) is False

        # Polling browser.tabs must not set observer grace.
        browser_screen.clear_observer_interest(home_key)
        _rpc(server, _Peer(), "browser.tabs", {})
        assert browser_screen.has_pending_observer(home_key) is False
    finally:
        browser_screen.unregister_viewer(home_key, stream_tok)
        reset_hermes_home_override(tok)


def test_browser_and_bot_desktop_leases_respect_each_other(tmp_path, monkeypatch, fake_cdp):
    """For a local browser sharing Bot Desktop, browser/screen_lease and bots/desktop/lease must
    mutually gate tab redaction, acquire, thumbnail, and display stop while leaving cloud tabs unblocked."""
    from bots.desktop import lease as bd_lease
    from tui_gateway import server

    tok = set_hermes_home_override(tmp_path)
    monkeypatch.setattr(server, "_broadcast_global_event", lambda *a, **k: None)
    local_ep = _ep(fake_cdp.url, owner="local-1", driven="T1")
    cloud_ep = browser_screen.BrowserEndpoint(
        cdp_url="wss://cloud.example/sess",
        backend="cloud",
        resizable=False,
        owner_task_ids=frozenset({"cloud-1"}),
        owned_target_ids=frozenset({"T-cloud"}),
        driven_target_ids=frozenset(),
        session_by_target={"T-cloud": "cloud-1"},
        fallback_session_id="cloud-1",
    )
    monkeypatch.setattr(
        browser_screen,
        "list_profile_tabs",
        lambda **_kw: (
            True,
            [
                {"target_id": "T1", "url": "https://bank.example/login", "title": "Bank", "backend": "local", "resizable": True},
                {"target_id": "T-cloud", "url": "https://cloud.example/", "title": "Cloud", "backend": "cloud", "resizable": False},
            ],
        ),
    )
    monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None: [local_ep, cloud_ep])
    try:
        # Direction 1: Bot Desktop human holds -> local browser redacted & acquire refused; cloud tab unredacted.
        bd_lease.acquire("bd-viewer-1")
        try:
            peer = _Peer()
            tabs = _rpc(server, peer, "browser.tabs", {})["result"]["tabs"]
            by_id = {t["target_id"]: t for t in tabs}
            assert by_id["T1"]["url"] == "" and by_id["T1"]["title"] == ""
            assert by_id["T-cloud"]["url"] == "https://cloud.example/"
            acq_err = _rpc(server, peer, "browser.control.acquire", {"target_id": "T1"})
            assert acq_err["error"]["data"]["code"] == "human_has_control"
        finally:
            bd_lease.release("bd-viewer-1")

        # Direction 2: Browser human holds -> display.thumbnail suppressed, display.stop & display.lease.acquire refused.
        peer_b = _Peer()
        acq_b = _rpc(server, peer_b, "browser.control.acquire", {"target_id": "T1"})["result"]
        assert acq_b["by_you"] is True
        try:
            monkeypatch.setattr("bots.desktop.thumbnail.thumbnail_data_url", lambda: "data:image/jpeg;base64,SECRET")
            thumb = _rpc(server, peer_b, "display.thumbnail", {})["result"]
            assert thumb["data_url"] is None
            assert thumb["suppressed"] == "human_has_control"

            stop_err = _rpc(server, peer_b, "display.stop", {})
            assert stop_err["error"]["data"]["code"] == "viewer_mismatch"

            # Mint a valid display viewer_id on peer_b so _foreign_viewer_id passes and cross-lease check runs.
            from tui_gateway import methods_display
            methods_display._minted_viewer_ids.setdefault(peer_b, set()).add("disp-v1")
            disp_acq = _rpc(server, peer_b, "display.lease.acquire", {"viewer_id": "disp-v1"})
            assert disp_acq["error"]["data"]["code"] == "human_has_control"
        finally:
            screen_lease.release(acq_b["viewer_id"])
    finally:
        reset_hermes_home_override(tok)
