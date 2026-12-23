"""display.install runs its worker inside the caller's profile scope; display.observe mints the viewer identity."""

from __future__ import annotations

import hashlib
import json
import threading

import pytest

from hermes_cli.dashboard_auth import ws_tickets
from tests.bot_desktop_lease import reset_lease


def test_install_worker_keeps_the_requested_profile_scope(tmp_path, monkeypatch):
    from hermes_constants import get_hermes_home
    from bots.desktop import install, runtime
    from tui_gateway import server

    named = tmp_path / "profiles" / "named"
    named.mkdir(parents=True)
    monkeypatch.setattr(server, "_profile_home", lambda name: str(named) if name == "named" else None)
    monkeypatch.setattr(runtime, "is_supported_host", lambda: True)
    monkeypatch.setattr(runtime, "install_command", lambda: "sudo apt-get install -y x")
    seen = {}
    done = threading.Event()

    def fake_install(*, ask_password, on_line, timeout_seconds=900.0, claimed=False):
        seen["home"] = str(get_hermes_home())
        done.set()
        return 0

    monkeypatch.setattr(install, "install_packages", fake_install)
    monkeypatch.setattr(server, "_broadcast_global_event", lambda *a, **k: None)
    resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "display.install", "params": {"profile": "named"}})
    assert resp["result"]["started"], resp
    assert done.wait(5)
    assert seen["home"] == str(named)


@pytest.fixture
def _fresh_lease():
    from bots.desktop import lease
    reset_lease()
    yield lease
    reset_lease()


def _call(server, method, params):
    return server.handle_request({"jsonrpc": "2.0", "id": 7, "method": method, "params": params})


def test_thumbnail_is_suppressed_while_a_human_holds_the_lease(monkeypatch, _fresh_lease):
    """The Desktop polls thumbnails on a timer; while a human drives the screen that grab would ship
    whatever they are typing to every connected client, so it must not touch the framebuffer at all."""
    from tui_gateway import server
    from bots.desktop import thumbnail

    grabs = []
    monkeypatch.setattr(thumbnail, "thumbnail_data_url", lambda: grabs.append(1) or "data:image/jpeg;base64,SECRET")
    _fresh_lease.acquire("viewer-1")
    result = _call(server, "display.thumbnail", {})["result"]
    assert result["data_url"] is None and result["suppressed"] == "human_has_control"
    assert grabs == [], "the framebuffer was grabbed while a human held the lease"
    _fresh_lease.release("viewer-1")
    assert _call(server, "display.thumbnail", {})["result"]["data_url"].endswith("SECRET")


def test_release_without_viewer_id_cannot_yank_another_viewers_lease(monkeypatch, tmp_path, _fresh_lease):
    """lease.release(None) skips the holder check, so a client that lost its viewer id (or a bare RPC)
    must be refused unless it forces; the holder's own (minted) viewer id and force keep working."""
    from tui_gateway import server
    from bots.desktop import runtime

    monkeypatch.setattr(runtime, "rfb_socket_path", lambda: tmp_path / "rfb.sock")
    mine = _call(server, "display.observe", {})["result"]["viewer_id"]
    _fresh_lease.acquire(mine)
    refused = _call(server, "display.lease.release", {})
    assert refused["error"]["data"]["code"] == "viewer_mismatch"
    assert _fresh_lease.get().holder == _fresh_lease.HUMAN
    assert _call(server, "display.lease.release", {"viewer_id": mine})["result"]["lease"]["holder"] == _fresh_lease.AGENT
    _fresh_lease.acquire("viewer-2")
    assert _call(server, "display.lease.release", {"force": True})["result"]["lease"]["holder"] == _fresh_lease.AGENT

def _rpc(server, method, params):
    return server.handle_request({"jsonrpc": "2.0", "id": 7, "method": method, "params": params})


def test_a_viewer_opened_from_a_browser_tab_signs_out_with_that_tab(monkeypatch, tmp_path):
    """The viewer ticket carries the credential digest the asking browser socket was admitted with,
    so /api/display/ws closes the viewer when that browser signs out; a native client's carries none."""
    import asyncio

    from hermes_cli import browser_credential, web_server, web_session_sockets
    from bots.desktop import runtime
    from tui_gateway import server

    monkeypatch.setattr(runtime, "rfb_socket_path", lambda: tmp_path / "rfb.sock")
    monkeypatch.setattr(web_server, "_SESSION_TOKEN", "a" * 43)
    signed_in = browser_credential.generation_of("a" * 43)

    class _Socket:
        async def close(self, code=1000, reason=""):
            pass

    class _Peer:
        def __init__(self, ws=None):
            self.ws = ws

        def write(self, obj):
            return True

    tab = _Peer(_Socket())

    async def admit():  # sockets are tracked from the server's loop
        web_session_sockets.track(tab.ws, signed_in)

    asyncio.run(admit())

    def ticket(peer):
        observed = server.dispatch({"jsonrpc": "2.0", "id": 11, "method": "display.observe", "params": {}}, peer)
        return ws_tickets.consume_ticket(observed["result"]["ticket"])

    assert ticket(tab)["admitted_with"] == signed_in
    assert "admitted_with" not in ticket(_Peer())
    assert "admitted_with" not in ticket(_Peer(_Socket()))  # a socket sign-out does not cover


def test_observe_mints_the_viewer_id_and_status_never_discloses_the_holder(monkeypatch, tmp_path):
    """A client cannot choose its viewer id (it would impersonate the holder and co-drive or release
    their lease), and no snapshot or broadcast carries the raw holder id — only a hash the holder
    itself can match."""
    from bots.desktop import lease, runtime
    from tui_gateway import server

    monkeypatch.setattr(runtime, "rfb_socket_path", lambda: tmp_path / "rfb.sock")
    reset_lease()
    broadcasts = []
    monkeypatch.setattr(server, "_broadcast_global_event", lambda ev, payload=None: broadcasts.append((ev, payload)))
    try:
        observed = _rpc(server, "display.observe", {"viewer_id": "victim"})["result"]
        assert observed["viewer_id"] != "victim"
        assert observed["viewer_id"] and len(observed["viewer_id"]) >= 16
        assert ws_tickets.consume_ticket(observed["ticket"])["viewer_id"] == observed["viewer_id"]
        holder = observed["viewer_id"]

        # Only the connection that minted an id may reuse it (a reconnecting pane keeps its lease).
        class _Peer:
            def write(self, obj):
                return True
        mine, other = _Peer(), _Peer()
        with_mine = server.dispatch({"jsonrpc": "2.0", "id": 8, "method": "display.observe", "params": {}}, mine)["result"]
        again = server.dispatch({"jsonrpc": "2.0", "id": 9, "method": "display.observe",
                                 "params": {"viewer_id": with_mine["viewer_id"]}}, mine)["result"]
        assert again["viewer_id"] == with_mine["viewer_id"]
        stolen = server.dispatch({"jsonrpc": "2.0", "id": 10, "method": "display.observe",
                                  "params": {"viewer_id": with_mine["viewer_id"]}}, other)["result"]
        assert stolen["viewer_id"] != with_mine["viewer_id"]

        _rpc(server, "display.status", {})  # installs the broadcast listener
        lease.acquire(holder)
        status = _rpc(server, "display.status", {})["result"]
        assert status["lease"]["holder"] == lease.HUMAN
        assert holder not in json.dumps(status)
        assert status["lease"]["viewer_hash"] == hashlib.sha256(holder.encode()).hexdigest()[:12]
        lease_events = [p for ev, p in broadcasts if ev == "display.lease"]
        assert lease_events and all(holder not in json.dumps(p) for p in lease_events)
    finally:
        reset_lease()


def test_stop_cannot_kill_the_screen_under_a_human_without_force(monkeypatch, _fresh_lease):
    """display.stop released the lease unconditionally before stopping Xvnc: any authenticated caller
    could yank a human mid-login and kill the screen under them. Same rule as display.lease.release."""
    from tui_gateway import server
    from bots.desktop import runtime

    stops = []
    monkeypatch.setattr(runtime, "stop", lambda: stops.append(1) or True)
    _fresh_lease.acquire("viewer-1")
    refused = _call(server, "display.stop", {})
    assert refused["error"]["data"]["code"] == "viewer_mismatch"
    assert _fresh_lease.get().holder == _fresh_lease.HUMAN and stops == []
    forced = _call(server, "display.stop", {"force": True})["result"]
    assert forced["stopped"] is True and stops == [1]
    assert _fresh_lease.get().holder == _fresh_lease.AGENT

    # The refusal must be decided in the SAME transition as the release: a takeover that lands after a
    # separate "is a human holding?" read but before the release would be acknowledged, then revoked.
    # Simulate it by making the release transition itself see a human (a write raced in under the lock).
    real_transition = _fresh_lease._transition

    def transition_after_takeover(profile_key, mutate):
        def mutate_seeing_human(lease_now):
            lease_now.holder, lease_now.viewer_id = _fresh_lease.HUMAN, "late-viewer"
            return mutate(lease_now)
        return real_transition(profile_key, mutate_seeing_human)

    monkeypatch.setattr(_fresh_lease, "_transition", transition_after_takeover)
    stops.clear()
    for method, params in (("display.stop", {}), ("display.lease.release", {})):
        res = _call(server, method, params)
        assert "error" in res and res["error"]["data"]["code"] == "viewer_mismatch", (method, res)
    assert stops == []


def test_lease_acquire_and_release_only_honour_an_id_this_connection_minted(monkeypatch, tmp_path, _fresh_lease):
    """The minted identity is worthless if acquire takes any string: a caller could acquire under a
    made-up id (evicting the human) or release with a guessed one. Both must insist on an id that
    display.observe minted for THIS connection."""
    from tui_gateway import server
    from bots.desktop import runtime

    monkeypatch.setattr(runtime, "rfb_socket_path", lambda: tmp_path / "rfb.sock")

    class _Peer:
        def write(self, obj):
            return True

    def rpc(peer, method, params):
        return server.dispatch({"jsonrpc": "2.0", "id": 3, "method": method, "params": params}, peer)

    mine, other = _Peer(), _Peer()
    minted = rpc(mine, "display.observe", {})["result"]["viewer_id"]
    forged = rpc(other, "display.lease.acquire", {"viewer_id": "made-up"})
    assert forged["error"]["data"]["code"] == "viewer_mismatch"
    assert _fresh_lease.get().holder == _fresh_lease.AGENT
    ok = rpc(mine, "display.lease.acquire", {"viewer_id": minted})["result"]
    assert ok["lease"]["holder"] == _fresh_lease.HUMAN
    # another connection presenting the holder's id (read off the wire) cannot release it either
    stolen = rpc(other, "display.lease.release", {"viewer_id": minted})
    assert stolen["error"]["data"]["code"] == "viewer_mismatch"
    assert _fresh_lease.get().holder == _fresh_lease.HUMAN
    assert rpc(mine, "display.lease.release", {"viewer_id": minted})["result"]["lease"]["holder"] == _fresh_lease.AGENT


def test_a_takeover_counts_as_use_of_an_idle_screen(monkeypatch, tmp_path, _fresh_lease):
    """The idle stop times out a human lease nothing has used for four windows. A takeover landing on a long
    idle screen, before its viewer's first frame stamps activity, must not read as an abandoned lease."""
    import os
    import time

    from tui_gateway import server
    from bots.desktop import runtime

    monkeypatch.setattr(runtime, "rfb_socket_path", lambda: tmp_path / "rfb.sock")
    monkeypatch.setattr(runtime, "state_dir", lambda: tmp_path)
    activity = tmp_path / "activity"
    activity.touch()
    old = time.time() - 3600
    os.utime(activity, (old, old))

    class _Peer:
        def write(self, obj):
            return True

    # The new lease is visible from the moment it is written (the screen's own idle check reads the file);
    # by then the stamp must already be there. The listener runs right after the write.
    seen_idle = []
    off = _fresh_lease.on_change(lambda _key, held: seen_idle.append(time.time() - activity.stat().st_mtime))
    try:
        peer = _Peer()
        minted = server.dispatch({"jsonrpc": "2.0", "id": 1, "method": "display.observe", "params": {}}, peer)["result"]["viewer_id"]
        resp = server.dispatch({"jsonrpc": "2.0", "id": 2, "method": "display.lease.acquire", "params": {"viewer_id": minted}}, peer)
    finally:
        off()
    assert resp["result"]["lease"]["holder"] == _fresh_lease.HUMAN
    assert seen_idle and seen_idle[0] < 60, f"the new lease was visible against a stale stamp: {seen_idle}"


def test_install_sudo_card_ignores_a_client_supplied_session_id(monkeypatch):
    """The sudo card is app-level: it goes to the connection that clicked Install (copy_context
    pins the transport) with an EMPTY session. Honouring params.session_id let a caller route the
    masked password card into ANOTHER window's chat; the wire contract now refuses the key outright
    (4000), and the request the handler sends carries no session either way."""
    from tui_gateway import server
    from bots.desktop import install, runtime

    monkeypatch.setattr(runtime, "is_supported_host", lambda: True)
    monkeypatch.setattr(runtime, "install_command", lambda: "sudo apt-get install -y x")
    monkeypatch.setattr(server, "_broadcast_global_event", lambda *a, **k: None)
    asked = threading.Event()
    blocks = []

    def fake_block(event, sid, payload, timeout=300, transport=None):
        blocks.append((event, sid))
        asked.set()
        return ""

    def fake_install(*, ask_password, on_line, timeout_seconds=900.0, claimed=False):
        ask_password()
        return -1

    monkeypatch.setattr(server, "_ask", fake_block)
    monkeypatch.setattr(install, "install_packages", fake_install)
    refused = _call(server, "display.install", {"session_id": "victim-session"})
    assert refused["error"]["code"] == 4000 and "session_id" in refused["error"]["message"], refused
    resp = _call(server, "display.install", {})
    assert resp["result"]["started"], resp
    assert asked.wait(5)
    assert blocks == [("display.install.sudo", "")], blocks


def test_install_sudo_answer_settles_only_on_the_socket_that_clicked_install(monkeypatch):
    """#161877: the canonical socket settles a tui_gateway server request only when it is pinned to
    that socket, so the unpinned sudo card's answer was dropped and the install read "" after 300 s."""
    from tui_gateway import server, server_requests
    from tui_gateway.transport import bind_transport, reset_transport
    from bots.desktop import install, runtime

    monkeypatch.setattr(runtime, "is_supported_host", lambda: True)
    monkeypatch.setattr(runtime, "install_command", lambda: "sudo apt-get install -y x")
    monkeypatch.setattr(server, "_broadcast_global_event", lambda *a, **k: None)
    frames, got, done, wrote = [], {}, threading.Event(), threading.Event()

    class _Transport:
        desktop_local = False

        def write(self, frame):
            frames.append(frame)
            wrote.set()
            return True

    asker, bystander = _Transport(), _Transport()

    def fake_install(*, ask_password, on_line, timeout_seconds=900.0, claimed=False):
        got["password"] = ask_password()
        done.set()
        return 0

    monkeypatch.setattr(install, "install_packages", fake_install)
    token = bind_transport(asker)
    try:
        assert _call(server, "display.install", {})["result"]["started"]
    finally:
        reset_transport(token)
    try:
        assert wrote.wait(5)
        answer = {"jsonrpc": "2.0", "id": frames[0]["id"], "result": {"value": "pw"}}
        assert frames[0]["method"] == "display.install.sudo"
        assert not server_requests.resolve_pinned_response(answer, bystander)
        assert server_requests.resolve_pinned_response(answer, asker)
        assert done.wait(5) and got["password"] == "pw"
    finally:
        for frame in frames:  # on failure, release the worker instead of leaving it on its 300 s wait
            server_requests.resolve_response({"jsonrpc": "2.0", "id": frame["id"], "result": {}}, asker)


def test_thumbnail_grabbed_across_a_takeover_is_suppressed(monkeypatch, _fresh_lease):
    """The human_holds() check happens before the grab; a takeover that lands while the framebuffer
    is being read means the returned frame may already show the human's session. The lease epoch
    must match before and after the grab or the frame is dropped."""
    from tui_gateway import server
    from bots.desktop import thumbnail

    def grab_while_human_takes_over():
        _fresh_lease.acquire("viewer-1")
        return "data:image/jpeg;base64,SECRET"

    monkeypatch.setattr(thumbnail, "thumbnail_data_url", grab_while_human_takes_over)
    result = _call(server, "display.thumbnail", {})["result"]
    assert result["data_url"] is None and result["suppressed"] == "human_has_control", result


def test_switch_sandbox_image_decides_only_a_pending_switch(monkeypatch, tmp_path):
    """The pane's button: refused when nothing is pending (a stale pane cannot rewrite config);
    otherwise the decision is made through the same module the CLI offer uses and the fresh
    status rides back."""
    from tui_gateway import server
    from hermes_cli import sandbox_image_switch as sw
    from bots.desktop import runtime

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sw, "pending", lambda: None)
    resp = _call(server, "display.switchSandboxImage", {"approve": True})
    assert "error" in resp and "pending" in resp["error"]["message"]

    decided = []
    switch = sw.PendingSwitch("old/base:1", "nousresearch/hermes-sandbox:desktop", ["hermes-a"])
    monkeypatch.setattr(sw, "pending", lambda: switch)
    monkeypatch.setattr(sw, "decide", lambda s, approve: decided.append((s, approve)) or s.target_image)
    monkeypatch.setattr(runtime, "status", lambda profile=None: runtime.DesktopStatus(
        profile="default", supported=True, installed=True, missing=[], running=False, pid=None, display=None,
        socket=None, geometry="1280x800", install_command=None, browser=None))
    resp = _call(server, "display.switchSandboxImage", {"approve": False})
    assert decided == [(switch, False)]
    assert resp["result"]["docker_image"] == "nousresearch/hermes-sandbox:desktop"
    assert resp["result"]["running"] is False and "lease" in resp["result"]


def test_display_status_caches_idle_and_invalidates_on_lease_change(monkeypatch, tmp_path, _fresh_lease):
    from bots.desktop import runtime
    from tui_gateway import methods_display, server

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(runtime, "state_dir", lambda: tmp_path)
    methods_display._invalidate_display_status_cache()
    calls = 0

    def fake_status(profile=None):
        nonlocal calls
        calls += 1
        return runtime.DesktopStatus(
            profile="default", supported=True, installed=True, missing=[], running=False, pid=None,
            display=None, socket=None, geometry="1280x800", install_command=None, browser=None,
        )

    monkeypatch.setattr(runtime, "status", fake_status)
    monkeypatch.setattr(server, "_broadcast_global_event", lambda *a, **k: None)
    first = _call(server, "display.status", {})["result"]
    second = _call(server, "display.status", {})["result"]
    assert calls == 1
    assert first["lease"]["holder"] == second["lease"]["holder"] == _fresh_lease.AGENT

    _fresh_lease.acquire("viewer-cache-test")
    third = _call(server, "display.status", {})["result"]
    assert calls == 2
    assert third["lease"]["holder"] == _fresh_lease.HUMAN
