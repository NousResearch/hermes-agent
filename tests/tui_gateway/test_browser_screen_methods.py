"""Tests for cross-platform browser screen JSON-RPC methods (``tui_gateway/methods_browser_screen.py``)."""

from __future__ import annotations

import json
import queue
import threading
from types import SimpleNamespace

import pytest
from websockets.sync.server import serve

from browser.screen import activity, targets as browser_screen, input as screen_input, lease as screen_lease
from hermes_cli.dashboard_auth import ws_tickets
from tests.waiting import wait_until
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
            if self.trigger_navigation_on_call == method and sid:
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
                continue  # Chromium withholds the reply until the dialog closes.
            conn.send(json.dumps({"id": mid, "result": {}}))

    def stop(self) -> None:
        screen_input.close_target_sessions(self.url)
        self._server.shutdown()


class _Peer:
    def __init__(self, ws=None):
        self.ws = ws
        self.replies = queue.Queue()

    def write(self, obj):
        if "id" in obj:
            self.replies.put(obj)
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
        driven_target_ids=frozenset({driven}),
        session_by_target={driven: owner},
    )


def _rpc(server, peer, method: str, params: dict) -> dict:
    reply = server.dispatch({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, peer)
    return peer.replies.get(timeout=5) if reply is None else reply


def test_tabs_observe_control_and_viewer_id_isolation(tmp_path, monkeypatch, fake_cdp):
    from tui_gateway import server

    tok = set_hermes_home_override(tmp_path)
    broadcasts: list[tuple[str, dict]] = []
    monkeypatch.setattr(server, "_broadcast_global_event", lambda ev, payload=None, **_kw: broadcasts.append((ev, payload)))
    monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None, **_kw: [_ep(fake_cdp.url)])
    ws_tickets._reset_for_tests()
    try:
        peer_a, peer_b = _Peer(), _Peer()

        # Idle browser.tabs poll when no browser is running must NOT stamp observer grace.
        monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None, **_kw: [])
        empty = _rpc(server, peer_a, "browser.tabs", {"session_id": "sess-1"})["result"]
        assert empty["running"] is False
        assert empty["tabs"] == []
        assert not activity.has_pending_observer(str(tmp_path), session_id="sess-1")

        monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None, **_kw: [_ep(fake_cdp.url)])
        listed = _rpc(server, peer_a, "browser.tabs", {"session_id": "sess-1"})["result"]
        assert listed["running"] is True
        assert len(listed["tabs"]) == 1
        assert listed["tabs"][0]["target_id"] == "T1"
        assert listed["tabs"][0]["owned"] is True
        assert listed["tabs"][0]["driven"] is True
        assert listed["tabs"][0]["resizable"] is True
        assert activity.has_pending_observer(str(tmp_path), session_id="sess-1")
        # Raw cdp_url must never leak to clients.
        assert "cdp_url" not in listed["tabs"][0]
        assert fake_cdp.url not in json.dumps(listed)

        # Observe mints a server-side viewer_id; client-supplied unknown id is ignored.
        obs = _rpc(server, peer_a, "browser.observe", {"target_id": "T1", "viewer_id": "forged"})["result"]
        assert activity.has_pending_observer(str(tmp_path), cdp_url=fake_cdp.url)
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

        # Only the holder can hand back the current tab.
        refused = _rpc(server, peer_b, "browser.control.release", {})
        assert refused["error"]["data"]["code"] == "not_holder"

        # Peer B's input is refused (not holder).
        denied = _rpc(
            server,
            peer_b,
            "browser.input",
            {"target_id": "T1", "viewer_id": obs_b["viewer_id"], "epoch": 1, "events": [{"kind": "click", "x": 10, "y": 20}]},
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
                "epoch": 1,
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
        resized = _rpc(server, peer_a, "browser.action", {"target_id": "T1", "viewer_id": vid_a, "epoch": 1, "action": "resize", "width": 800, "height": 600})["result"]
        assert resized["width"] == 800 and resized["height"] == 600
        reloaded = _rpc(server, peer_a, "browser.action", {"target_id": "T1", "viewer_id": vid_a, "epoch": 1, "action": "reload"})["result"]
        assert reloaded["ok"] is True

        # Losing a socket mid-login is not consent for the agent to read the screen.
        server.unregister_live_transport(peer_a)
        status = _rpc(server, peer_b, "browser.control.status", {"viewer_id": vid_a})["result"]
        assert not status["by_you"] and status["lease"]["holder"] == "human"
        assert "error" in _rpc(server, peer_b, "browser.control.acquire", {"target_id": "T1"})
        assert not any(m == "Emulation.clearDeviceMetricsOverride" for m, _ in fake_cdp.calls)
        held = screen_lease.get()
        assert 0 < held.idle_timeout_s <= 300
        with monkeypatch.context() as clock:
            clock.setattr(screen_lease.time, "time", lambda: held.last_activity + held.idle_timeout_s + 1)
            assert not screen_lease.human_holds()
            wait_until(lambda: any(m == "Emulation.clearDeviceMetricsOverride" for m, _ in fake_cdp.calls))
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
    monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None, **_kw: [_ep(srv.url)])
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
                "epoch": 1,
                "events": [
                    {"kind": "click", "x": 10, "y": 10},
                    {"kind": "text", "text": "must-not-send"},
                ],
            },
        )["result"]
        assert res["sent"] == 1
        assert res["navigated"] is True
        assert not any(m == "Input.insertText" for m, _ in srv.calls)

        bad_reload = _rpc(server, peer, "browser.action", {"target_id": "T1", "viewer_id": vid, "epoch": 1, "action": "reload"})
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
        lambda home_key=None, **_kw: [_ep(srv_b.url, driven="TB")] if hermes_home_key(home_key) == key_b else [_ep(srv_a.url, driven="TA")],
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
        driven_target_ids=frozenset({"T1"}),
        session_by_target={"T1": "sess-A", "T2": "sess-B"},
    )
    tok = set_hermes_home_override(tmp_path)
    monkeypatch.setattr(server, "_broadcast_global_event", lambda *a, **k: None)
    monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None, **_kw: [ep])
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
            {"target_id": "T1", "viewer_id": vid_a, "epoch": 1, "action": "resize", "width": 800, "height": 600},
        )
        assert "error" in bad_resize
        assert "resized" in bad_resize["error"]["message"].lower()

        # A different viewer can take over only after handback.
        assert "error" in _rpc(server, peer_b, "browser.control.acquire", {"target_id": "T1"})
        assert "result" in _rpc(server, peer_a, "browser.control.release", {"target_id": "T1", "viewer_id": vid_a, "epoch": 1})
        assert "result" in _rpc(server, peer_b, "browser.control.acquire", {"target_id": "T1"})
        stale_input = _rpc(
            server,
            peer_a,
            "browser.input",
            {"target_id": "T1", "viewer_id": vid_a, "epoch": 1, "events": [{"kind": "text", "text": "late"}]},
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
    monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None, **_kw: [_ep(secret_url)])
    monkeypatch.setattr(
        browser_screen,
        "resolve_target",
        lambda tid, home_key=None, endpoint_url=None: (_ep(secret_url), {"target_id": tid, "url": "https://a.test/", "title": "A", "resizable": True, "backend": "local"}),
    )
    monkeypatch.setattr(
        "browser.screen.input.dispatch_input",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError(f"boom at {secret_url}")),
    )
    try:
        peer = _Peer()
        vid = _rpc(server, peer, "browser.control.acquire", {"target_id": "T1"})["result"]["viewer_id"]
        err = _rpc(server, peer, "browser.input", {"target_id": "T1", "viewer_id": vid, "epoch": 1, "events": [{"kind": "text", "text": "x"}]})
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
        peer = _Peer(ws)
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


@pytest.mark.parametrize("registered", [False, True])
def test_inspection_is_neither_execution_nor_ownership(tmp_path, monkeypatch, fake_cdp, registered):
    from browser import session
    from browser.supervisor import CDPSupervisor, SUPERVISOR_REGISTRY

    fake_cdp.targets.append({"targetId": "T2", "type": "page", "url": "https://example.com/help"})
    home = hermes_home_key(tmp_path)
    supervisor = CDPSupervisor("alice", fake_cdp.url)
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {"alice": supervisor})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", {"alice": home})
    record = {"cdp_url": fake_cdp.url, "home_key": home, "owner_task_id": "alice", "features": {}}
    monkeypatch.setattr(session, "_active_sessions", {"alice": record} if registered else {})
    token = set_hermes_home_override(tmp_path)
    try:
        supervisor.set_driven_target("T1")
        supervisor.set_driven_target("T2", by_exec=False)
        _, tabs = browser_screen.list_profile_tabs(session_id="alice", only_owned=True)
        assert [(tab["target_id"], tab["driven"]) for tab in tabs] == [("T1", True)]
        fake_cdp.targets.pop(0)
        assert browser_screen.list_profile_tabs(session_id="alice", only_owned=True) == (True, [])
    finally:
        reset_hermes_home_override(token)


def test_control_is_pinned_to_the_observed_tab_and_generation(tmp_path, monkeypatch, fake_cdp):
    from tui_gateway import server

    fake_cdp.targets.append({"targetId": "T2", "type": "page", "url": "https://example.com/login"})
    monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None, **_kw: [_ep(fake_cdp.url)])
    token = set_hermes_home_override(tmp_path)
    try:
        peer = _Peer()
        def rpc(method, **params):
            return _rpc(server, peer, "browser." + method, params)

        assert "error" in rpc("observe", target_id="T1", session_id="other")
        view = rpc("observe", target_id="T1", session_id="sess-1")["result"]
        viewer = view["viewer_id"]
        assert "error" in rpc("control.acquire", viewer_id=viewer, target_id="T2")
        first = rpc("control.acquire", viewer_id=viewer, target_id="T1")["result"]
        held = {"viewer_id": viewer, "target_id": "T1", "epoch": first["lease"]["epoch"]}
        wrong = {**held, "target_id": "T2"}
        assert "error" in rpc("input", **wrong, events=[{"kind": "text", "text": "wrong"}])
        assert "error" in rpc("action", **wrong, action="reload")
        assert "error" in rpc("control.release", **wrong)
        assert "error" in _rpc(server, _Peer(), "browser.control.acquire", {"target_id": "T1"})
        assert "result" in rpc("control.release", **held)
        assert "result" in rpc("control.acquire", viewer_id=viewer, target_id="T1")
        assert "error" in rpc("input", **held, events=[{"kind": "text", "text": "late"}])
        assert "error" in rpc("control.release", **held)
        assert not any(m.startswith("Input.") for m, _ in fake_cdp.calls)
    finally:
        reset_hermes_home_override(token)


def test_created_page_survives_idle_but_never_inherits_a_closed_execution_target(tmp_path, monkeypatch, fake_cdp):
    from browser import session_cdp
    from browser.supervisor import CDPSupervisor, SUPERVISOR_REGISTRY

    token = set_hermes_home_override(tmp_path)
    try:
        supervisor = CDPSupervisor("alice", fake_cdp.url)
        monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {"alice": supervisor})
        monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", {"alice": hermes_home_key(tmp_path)})
        monkeypatch.setattr(SUPERVISOR_REGISTRY, "_idle_tabs", {})
        monkeypatch.setattr(session_cdp, "get_cdp_override_raw", lambda: fake_cdp.url)
        supervisor.record_created_pages(["T1"])
        assert SUPERVISOR_REGISTRY.retire_idle_tab("alice")
        _, tabs = browser_screen.list_profile_tabs(session_id="alice", only_owned=True)
        assert [(t["target_id"], t["driven"], t["execution_closed"]) for t in tabs] == [("T1", False, False)]
        monkeypatch.setattr(CDPSupervisor, "start", lambda self, timeout: None)
        resumed = SUPERVISOR_REGISTRY.get_or_start("alice", fake_cdp.url)
        resumed.set_driven_target("closed")
        resumed.set_driven_target("T1", by_exec=False)
        _, tabs = browser_screen.list_profile_tabs(session_id="alice", only_owned=True)
        assert [(t["target_id"], t["driven"], t["execution_closed"]) for t in tabs] == [("T1", False, True)]
    finally:
        reset_hermes_home_override(token)


@pytest.mark.parametrize("order", [("alice", "bob"), ("bob", "alice")])
def test_conflicting_target_claims_never_pick_a_session(order, tmp_path, monkeypatch, fake_cdp):
    from browser.supervisor import CDPSupervisor, SUPERVISOR_REGISTRY

    home = hermes_home_key(tmp_path)
    supervisors = {task: CDPSupervisor(task, fake_cdp.url) for task in order}
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", supervisors)
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", dict.fromkeys(order, home))
    supervisors["alice"].record_created_pages(["T1"])
    supervisors["bob"].set_driven_target("T1")
    for task in order:
        assert browser_screen.list_profile_tabs(session_id=task, only_owned=True, home_key=home) == (True, [])


def test_click_opening_dialog_does_not_wait_or_send_the_next_input(fake_cdp):
    fake_cdp.trigger_dialog_on_call = "Input.dispatchMouseEvent"
    result = screen_input.dispatch_input(fake_cdp.url, "T1", [
        {"kind": "click", "x": 20, "y": 30},
        {"kind": "text", "text": "never sent"},
    ])
    assert result["sent"] == 1 and result["blocked_by_dialog"]
    assert [m for m, _ in fake_cdp.calls if m.startswith("Input.")] == ["Input.dispatchMouseEvent"]


def test_local_takeover_excludes_desktop_both_ways_but_remote_is_independent(tmp_path, monkeypatch, fake_cdp):
    from dataclasses import replace
    from bots.desktop import lease as desktop, runtime
    from tui_gateway import server

    token = set_hermes_home_override(tmp_path)
    peer = _Peer()
    ep = _ep(fake_cdp.url)
    monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None, **_kw: [ep])
    monkeypatch.setattr(runtime, "rfb_socket_path", lambda: tmp_path / "rfb.sock")
    try:
        display = _rpc(server, peer, "display.observe", {})["result"]
        claim = {"viewer_id": display["viewer_id"]}
        desktop.acquire("other")
        tab = _rpc(server, peer, "browser.tabs", {})["result"]["tabs"][0]
        assert not tab["title"] and not tab["url"]
        for method in ("browser.observe", "browser.control.acquire"):
            assert _rpc(server, peer, method, {"target_id": "T1"})["error"]["data"]["code"] == "browser_busy"
        ep = replace(ep, backend="cdp_override", resizable=False)
        assert _rpc(server, peer, "browser.tabs", {})["result"]["tabs"][0]["title"]
        assert _rpc(server, peer, "browser.control.acquire", {"target_id": "T1"})["result"]["by_you"]
        desktop.release("other")
        assert "result" in _rpc(server, peer, "display.observe", {})
        screen_lease.release()
        ep = replace(ep, backend="local")
        assert _rpc(server, peer, "browser.control.acquire", {"target_id": "T1"})["result"]["by_you"]
        for method, params in [("display.observe", {}), ("display.lease.acquire", claim)]:
            assert _rpc(server, peer, method, params)["error"]["data"]["code"] == "browser_busy"
        assert not desktop.human_holds()
        assert _rpc(server, peer, "display.thumbnail", {})["result"]["suppressed"] == "human_has_control"
    finally:
        server.unregister_live_transport(peer)
        reset_hermes_home_override(token)


def test_browser_worker_keeps_gestures_and_handback_ordered(tmp_path, monkeypatch, fake_cdp):
    from tui_gateway import server

    token = set_hermes_home_override(tmp_path)
    peer = _Peer()
    monkeypatch.setattr(browser_screen, "discover_profile_endpoints", lambda home_key=None, **_kw: [_ep(fake_cdp.url)])
    entered, finish = threading.Event(), threading.Event()

    def gesture(*args, **kwargs):
        entered.set()
        assert finish.wait(5)
        return {"sent": 1}

    monkeypatch.setattr(screen_input, "dispatch_input", gesture)
    try:
        held = _rpc(server, peer, "browser.control.acquire", {"target_id": "T1"})["result"]
        control = {"target_id": "T1", "viewer_id": held["viewer_id"], "epoch": held["lease"]["epoch"]}
        events = [{"kind": "mouse", "action": "hover", "x": 1, "y": 2}]
        assert server.dispatch({"id": 2, "method": "browser.input", "params": {**control, "events": events}}, peer) is None
        assert entered.wait(3)
        assert screen_lease.get().last_activity == held["lease"]["last_activity"]
        assert server.dispatch({"id": 3, "method": "browser.control.release", "params": control}, peer) is None
        assert server.dispatch({"id": 4, "method": "unknown"}, peer)["error"]["code"] == -32601
        assert screen_lease.human_holds()
        # The client already sent its handback before closing the socket.
        server.unregister_live_transport(peer)
        finish.set()
        replies = [peer.replies.get(timeout=5), peer.replies.get(timeout=5)]
        assert [r["id"] for r in replies] == [2, 3]
        assert replies[0]["result"]["sent"] == 1
        assert replies[1]["result"]["lease"]["holder"] == "agent"
    finally:
        finish.set()
        server.unregister_live_transport(peer)
        reset_hermes_home_override(token)
