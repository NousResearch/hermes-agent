"""``client.hello`` — the post-upgrade handshake folded into ONE round trip (``gateway/session_hello``).

The authority serves it because the replay it batches is owner state: every window comes from the
connection's own ``session.events.since``, so ``truncated`` / ``snapshot_required`` / epoch rules and
the reconnect bookkeeping behind them are unchanged. These tests pin the FOLD: one answer carrying the
capabilities result (the same seam ``client.capabilities`` uses), the skin etag the ready frame
carried, one window per watermark and the deduped open requests — and a per-session refusal that
costs only that session's window.
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from persistence.core.errors import AuthorityRefusal


class _Transport:
    """What the fold reads and advertises on: the skin etag the ready frame carried."""

    def __init__(self, skin_etag="etag-1"):
        self.skin_etag = skin_etag


class _Connection:
    """An authority connection with a canned ``events_since``: the only replay the fold may use."""

    def __init__(self, windows):
        self.transport = _Transport()
        self.actor = SimpleNamespace(profile_id="owned")
        self.calls = []
        self._windows = windows

    async def events_since(self, ref, params):
        self.calls.append((ref.session_id, dict(params)))
        window = self._windows.get(ref.session_id)
        if window is None:
            raise AuthorityRefusal("not_found")
        return window


def _window(events=(), latest=0, truncated=False, open_requests=()):
    return {"events": list(events), "latest_seq": latest, "last_sequence": latest, "epoch": "proc-1",
            "replay_epoch": "proc-1", "truncated": truncated, "snapshot_required": truncated,
            "count": len(events), "open_requests": list(open_requests)}


def _contract():
    from tui_gateway.contracts.registry import CANONICAL_METHODS
    return CANONICAL_METHODS["client.hello"]


@pytest.mark.asyncio
async def test_the_fold_answers_every_watermark_capabilities_and_the_skin_etag_in_one_result():
    from gateway import session_hello

    frame = {"type": "message.complete", "session_id": "s1", "seq": 6, "payload": {}, "replay_epoch": "proc-1"}
    connection = _Connection({
        "s1": _window([frame], latest=6,
                      open_requests=[{"id": "srq-1", "method": "approval", "params": {"session_id": "s1"}}]),
        "s2": _window(latest=7, open_requests=[{"id": "srq-1", "method": "approval", "params": {"session_id": "s2"}},
                                               {"id": "srq-2", "method": "clarify", "params": {"session_id": "s2"}}]),
    })
    result = await session_hello.hello(connection, None, {
        "capabilities": {"server_requests": True},
        "replay_epoch": "proc-1",
        "watermarks": {"s1": 4, "s2": 7},
        "session_epochs": {"s2": "sid-epoch"},
    })

    # One cursor per session, with that session's own epoch as the qualifier (never the process one).
    assert connection.calls == [("s1", {"last_seen": 4}), ("s2", {"last_seen": 7, "replay_epoch": "sid-epoch"})]
    assert [window["session_id"] for window in result["per_session_replay"]] == ["s1", "s2"]
    assert result["per_session_replay"][0]["events"] == [frame]
    assert result["per_session_replay"][0]["open_requests"] is None  # the union is the answer's own field
    assert result["skin_etag"] == "etag-1"
    assert result["capabilities_result"]["declines_not_shown"] is True
    assert result["capabilities_result"]["canonical_clarify_batch"] is True
    assert result["capabilities_result"]["project_sessions_paging"] is True
    # Every open request, once, across the replayed sessions.
    assert [request["id"] for request in result["open_requests"]] == ["srq-1", "srq-2"]
    _contract().result.model_validate(result)


@pytest.mark.asyncio
async def test_a_refused_session_costs_only_its_own_window():
    from gateway import session_hello

    connection = _Connection({"s2": _window(latest=7)})
    result = await session_hello.hello(connection, None, {"watermarks": {"s1": 4, "s2": 7}})

    refused, answered = (result["per_session_replay"][0], result["per_session_replay"][1])
    assert (refused["session_id"], refused["error"]) == ("s1", "not_found")
    assert refused["events"] == [] and refused["truncated"] is False
    assert (answered["session_id"], answered["error"]) == ("s2", None)
    assert answered["latest_seq"] == 7
    _contract().result.model_validate(result)


@pytest.mark.asyncio
async def test_a_bad_cursor_is_refused_per_session_without_asking_the_owner():
    from gateway import session_hello

    connection = _Connection({})
    result = await session_hello.hello(connection, None, {"watermarks": {"s1": -1}})

    assert connection.calls == []
    assert (result["per_session_replay"][0]["session_id"], result["per_session_replay"][0]["error"]) == \
        ("s1", "invalid_params")
    _contract().result.model_validate(result)


@pytest.mark.asyncio
async def test_a_cold_watermarkless_hello_still_answers():
    """No watermarks (a first connect): the fold is still the connection's ONE handshake round trip."""
    from gateway import session_hello

    connection = _Connection({})
    result = await session_hello.hello(connection, None, {})

    assert result["per_session_replay"] == [] and result["open_requests"] == []
    assert result["capabilities_result"]["server_requests"]  # the answer clients gate on
    _contract().result.model_validate(result)


def test_a_restart_wait_still_admits_the_folded_handshake():
    """An interactive socket reconnecting during a restart's after-turn wait may read replay and
    apply capabilities with ``session.events.since``; the fold of those two must be admitted too."""
    from gateway.drain_control import RESTART_WAIT_WS_METHODS

    assert {"client.hello", "session.events.since"} <= RESTART_WAIT_WS_METHODS


# ── Through the native socket's real dispatch: the shared capabilities seam ──────────────────────


async def _request(connection, transport, rid, method, params):
    from tests.waiting import async_wait_until
    from tui_gateway.ws import _dispatch_request

    request = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}
    reply = await _dispatch_request(connection, request, method, transport)
    if reply is None:
        def written():
            return next((f for f in transport.frames if isinstance(f, dict) and f.get("id") == rid), None)
        await async_wait_until(written, timeout=20)
        reply = written()
    return reply


@pytest.mark.asyncio
async def test_hello_and_client_capabilities_answer_and_apply_the_same_declaration(tmp_path, monkeypatch):
    from tests.tui_gateway.test_client_identity_hello import _hello_connection
    from tui_gateway import server_requests

    conn, connection, peer = await _hello_connection(tmp_path, monkeypatch)
    try:
        declaration = {"server_requests": True, "client": {"name": "hermes-webapp", "kind": "webapp"}}
        hello = await _request(connection, peer, 1, "client.hello", {"capabilities": declaration})
        assert "result" in hello, hello
        assert peer.client_identity == {"name": "hermes-webapp", "kind": "webapp"}
        assert peer in server_requests._answering_clients
        capabilities = await _request(connection, peer, 2, "client.capabilities", declaration)
        assert "result" in capabilities, capabilities
        assert hello["result"]["capabilities_result"] == capabilities["result"]
        assert capabilities["result"]["client_activity"] is True
        assert capabilities["result"]["project_sessions_paging"] is True
    finally:
        server_requests.forget(peer)
        await connection.close()
        await conn.connection.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [{"name": "Hermes"}, {"name": "x", "version": "v 1"}])
async def test_a_malformed_client_in_the_hello_is_refused_before_anything_applies(tmp_path, monkeypatch, bad):
    from tests.tui_gateway.test_client_identity_hello import _hello_connection
    from tui_gateway import server_requests

    conn, connection, peer = await _hello_connection(tmp_path, monkeypatch)
    try:
        await _request(connection, peer, 1, "client.capabilities", {"client": {"name": "hermes-desktop"}})
        refused = await _request(connection, peer, 2, "client.hello",
                                 {"capabilities": {"server_requests": True, "client": bad}})
        assert refused["error"]["code"] == 4001, refused
        assert peer.client_identity == {"name": "hermes-desktop"}
        assert peer not in server_requests._answering_clients
    finally:
        server_requests.forget(peer)
        await connection.close()
        await conn.connection.close()


_DEVICE = {"device_id": "testdevice01", "mode": "always", "os": "linux", "os_version": "Linux", "arch": "x64",
           "hostname": "box", "username": "u", "home": "/home/u", "shell": "bash", "shell_available": True,
           "cwd": "/home/u", "temp_dir": "/tmp", "off_profiles": ["elsewhere"]}


async def _draining_chat(tmp_path, monkeypatch, *, off_here=False):
    """A local chat whose sticky device ("always") was declared by an earlier socket of this computer and
    saved connection; the owner then drains and a fresh socket (*peer*, no device yet) reconnects.
    ``off_here``: this agent was already turned Off on that connection before the drain."""
    from gateway import user_device_bridge
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authority import LiveSession
    from gateway.session_controls import _profile_label
    from tests.tui_gateway.test_client_identity_hello import _hello_connection
    from tui_gateway import server
    from tui_gateway.connection_capabilities import apply_client_capabilities

    conn, connection, peer = await _hello_connection(tmp_path, monkeypatch)
    monkeypatch.setattr(connection, "_operator", True)
    peer.auth_identity = {**(peer.auth_identity or {}), "provider": "local", "native_bootstrap": True}
    boots = []
    monkeypatch.setattr(server, "begin_local_desktop_boot", lambda: boots.append(1))
    authority = conn.authority
    mine = _profile_label(authority.profile_id)
    apply_client_capabilities(peer, {"device": _DEVICE})
    authority.sessions["desk-chat"] = LiveSession(SessionSource(platform=Platform.LOCAL, chat_id="local"), "local:desk")
    user_device_bridge.note_connection(authority, "desk-chat", peer)
    if off_here:
        apply_client_capabilities(peer, {"device": {**_DEVICE, "off_profiles": ["elsewhere", mine]}})
    earlier = type("EarlierSocket", (), {"user_device": dict(peer.user_device)})()
    user_device_bridge.session_route(authority, "desk-chat").transport = earlier  # that socket went away
    peer.user_device = None
    monkeypatch.setattr(authority.runner, "_draining", True, raising=False)

    def state():
        found = user_device_bridge.session_route(authority, "desk-chat")
        return (found.descriptor["mode"], found.withdrawn, found.transport is earlier,
                getattr(peer, "user_device", None), bool(boots), peer.desktop_local)

    return conn, connection, peer, state, mine


def _handshake(folded, **declaration):
    return ("client.hello", {"capabilities": declaration}) if folded else ("client.capabilities", declaration)


@pytest.mark.asyncio
@pytest.mark.parametrize("folded", [False, True])
async def test_a_client_reconnecting_into_a_restart_wait_can_answer_but_not_reconfigure(tmp_path, monkeypatch, folded):
    """#151379: a client declaring itself with ``client.capabilities`` (the TUI, any client without the
    fold) was refused ``runtime_draining`` in the after-turn wait, so the turn's prompt failed as "not
    sent". On a draining owner either handshake registers the responder and label; the socket gets no
    device, and a device in the declaration only withdraws existing routes. A refused declaration
    changes nothing."""
    from tui_gateway import server_requests

    conn, connection, peer, state, mine = await _draining_chat(tmp_path, monkeypatch)
    ask = {**_DEVICE, "mode": "ask"}
    untouched = ("always", False, True, None, False, False)
    try:
        reply = await _request(connection, peer, 1, *_handshake(
            folded, server_requests=True, client={"name": "hermes-tui"}, device=ask, desktop_local=True))
        assert "result" in reply, reply
        assert peer in server_requests._answering_clients and peer.client_identity == {"name": "hermes-tui"}
        assert state() == untouched
        refused = await _request(connection, peer, 2, *_handshake(folded, client={"name": "Bad Name"}, device=None))
        assert refused["error"]["code"] == 4001 and state() == untouched
        await _request(connection, peer, 3, *_handshake(folded, device={**ask, "off_profiles": ["elsewhere", mine]}))
        assert state() == ("always", True, True, None, False, False)  # withdrawn in place, mode untouched
        await _request(connection, peer, 4, *_handshake(folded, device=_DEVICE))  # On again: not while draining
        assert state() == ("always", True, True, None, False, False)
        refused = await _request(connection, peer, 5, "session.create", {})
        assert refused["error"]["data"]["reason"] == "runtime_draining", refused
    finally:
        server_requests.forget(peer)
        await connection.close()
        await conn.connection.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("folded", [False, True])
@pytest.mark.parametrize("withdrawal", ["null", "off", "profile", "connection", "allowlist"])
async def test_a_withdrawal_in_a_restart_wait_survives_resume_and_redeclare(tmp_path, monkeypatch, folded, withdrawal):
    """The bridge enforces the drain rule for every path: after a withdrawal, neither a ``session.resume``
    on the same socket (SessionAuthority.subscribe -> note_connection) nor the client re-sending its old
    "always" declaration (redeclareDevice) reconnects the withdrawn route, before or after the drain."""
    import asyncio
    from types import SimpleNamespace

    from gateway import user_device_bridge as bridge
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local_migration import bind_native_transport
    from tui_gateway import server_requests
    from tui_gateway.ws import WSTransport

    class Peer(WSTransport):
        def write(self, obj):
            self.frames.append(obj)
            return True

    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    runner = SimpleNamespace(_session_db=store.persistence, session_store=store, _draining=False, adapters={},
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
                             _peek_session_state=lambda key: None, _running=True,
                             session_runtime_descriptor={"drain_reason": "restart_wait"})
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id="owner-1")
    ident = {"provider": "local", "user_id": "uid:desk", "profile_id": str(tmp_path), "instance_id": "owner-1",
             "native_bootstrap": True}
    peer = Peer(object(), asyncio.get_running_loop(), auth_identity=ident)
    peer.frames = []
    connection = AuthorityConnection(authority, peer, ident, operator=True)
    bind_native_transport(authority, connection.actor, ident)
    original = {**_DEVICE, "off_profiles": [], "connection_id": "conn1"}
    if withdrawal == "allowlist":
        original["on_profiles"] = [bridge._profile_label(authority.profile_id), "kept"]
    try:
        assert "result" in await _request(connection, peer, 1, *_handshake(folded, server_requests=True, device=original))
        created = await _request(connection, peer, 2, "session.create", {})
        sid = created["result"]["session_id"]
        route = bridge.session_route(authority, sid)
        assert route is not None and route.connected() and not route.withdrawn
        runner._draining = True
        if withdrawal == "connection":
            other = {"device_id": original["device_id"], "mode": "off", "connection_id": "conn2"}
            assert "result" in await _request(connection, peer, 20, *_handshake(folded, device=other))
            bridge.note_connection(authority, sid, SimpleNamespace(user_device=other))
            assert route.connected() and not route.withdrawn
            assert peer.user_device["mode"] == "always"
        first = {"null": None, "off": {"device_id": original["device_id"], "mode": "off"},
                 "connection": {"device_id": original["device_id"], "mode": "off", "connection_id": "conn1"},
                 "allowlist": {**original, "on_profiles": ["kept", "new"]},
                 "profile": {**original, "off_profiles": [bridge._profile_label(authority.profile_id)]}}[withdrawal]
        assert "result" in await _request(connection, peer, 3, *_handshake(folded, device=first))
        for rid, step in ((4, "resume"), (5, "redeclare"), (6, "resume")):
            if step == "resume":
                assert "result" in await _request(connection, peer, rid, "session.resume", {"session_id": sid})
            else:
                await _request(connection, peer, rid, *_handshake(folded, device=original))
            assert route.withdrawn and not route.connected(), (step, withdrawal)
            if withdrawal == "allowlist":
                assert peer.user_device["on_profiles"] == ["kept"]
            elif withdrawal != "profile":
                assert (getattr(peer, "user_device", None) or {}).get("mode") != "always"
            if withdrawal == "connection":
                assert not route.device_off
        runner._draining = False  # the restart was called off: what the wait withdrew stays withdrawn
        assert "result" in await _request(connection, peer, 7, "session.resume", {"session_id": sid})
        assert route.withdrawn
    finally:
        server_requests.forget(peer)
        await connection.close()


# ── The ready frame and gateway.capabilities: advertised per connection ───────────────────────────


def _ready_payload(monkeypatch, scope):
    """``gateway.ready`` and the transport ``handle_ws`` built, for a socket with *scope*."""
    from gateway import session_controls
    from tui_gateway import server, ws as ws_mod

    class FakeConnection:
        def __init__(self, authority, transport, identity, operator=False):
            self.actor = type("Actor", (), {"capabilities": frozenset(), "profile_id": "p"})()

        async def close(self):
            pass

    monkeypatch.setattr(session_controls, "AuthorityConnection", FakeConnection)
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 0)
    monkeypatch.setattr(server, "resolve_skin", lambda: {"name": "slate", "colors": {"a": "#fff"}})
    transports = []
    real = ws_mod.WSTransport

    def capture(*args, **kwargs):
        transports.append(real(*args, **kwargs))
        return transports[-1]

    monkeypatch.setattr(ws_mod, "WSTransport", capture)
    sent = []

    class FakeWS:
        async def accept(self, **_kw):
            pass

        async def send_text(self, line):
            sent.extend(json.loads(part) for part in line.splitlines() if part.strip())

        async def receive_text(self):
            raise ws_mod._WebSocketDisconnect()

        async def close(self, **_kw):
            pass

    FakeWS.scope = scope
    asyncio.run(ws_mod.handle_ws(FakeWS(), auth_identity={"user_id": "u"}))
    return sent[0]["params"]["payload"], transports[0]


def test_the_ready_frame_advertises_the_fold_and_the_skin_etag_per_connection(monkeypatch):
    from tui_gateway import server
    from tui_gateway.change_watcher import skin_etag

    expected = skin_etag({"name": "slate", "colors": {"a": "#fff"}})
    assert expected
    owned, owned_transport = _ready_payload(monkeypatch, {"hermes.session_authority": object()})
    assert (owned["resumed_handshake"], owned["skin_etag"]) == (True, expected)
    assert (owned_transport.has_session_authority, owned_transport.skin_etag) == (True, expected)
    plain, plain_transport = _ready_payload(monkeypatch, {})
    assert (plain["resumed_handshake"], plain["skin_etag"]) == (False, expected)
    assert plain_transport.has_session_authority is False

    def capabilities(transport):
        reply = server.dispatch({"jsonrpc": "2.0", "id": 1, "method": "gateway.capabilities", "params": {}}, transport)
        return reply["result"]["resumed_handshake"]

    assert (capabilities(owned_transport), capabilities(plain_transport)) == (True, False)


# ── The skin's content etag: resolved once per skin state ─────────────────────────────────────────


def test_the_skin_is_resolved_once_per_skin_state_and_its_etag_follows_the_content(tmp_path, monkeypatch):
    import threading
    from tui_gateway import server

    (tmp_path / "config.yaml").write_text("display: {skin: slate}\n")
    monkeypatch.setattr(server, "_hermes_home", str(tmp_path))
    monkeypatch.setattr(server, "_cfg_cache", None)
    calls, caller = [], threading.current_thread()
    palette = {"a": "#fff"}

    def resolve():
        # The process-wide change watcher, once any earlier test started it, also resolves this skin.
        if threading.current_thread() is caller:
            calls.append(1)
        return {"name": "slate", "colors": dict(palette)}

    monkeypatch.setattr(server, "resolve_skin", resolve)
    first = server.resolve_skin_with_etag()
    assert server.resolve_skin_with_etag() == first and len(calls) == 1  # a reconnect reuses it
    assert first[1] and first[1] == server.skin_etag(first[0])

    # A live colour edit of the active skin's file moves its signature: resolved again, new etag.
    (tmp_path / "skins").mkdir()
    (tmp_path / "skins" / "slate.yaml").write_text("name: slate\n")
    palette["a"] = "#000"
    edited = server.resolve_skin_with_etag()
    assert len(calls) == 2 and edited[1] != first[1]
    assert server.skin_etag({}) == ""


@pytest.mark.parametrize("config_yaml", [
    "display: true\n",
    "display:\n  skin: 123\n",
    "display:\n  skin: true\n",
])
def test_malformed_display_or_skin_config_falls_back_to_default_skin_for_ready_and_etag(
        tmp_path, monkeypatch, config_yaml):
    """A malformed display setting (e.g. ``display: true`` or a non-string ``display.skin``)
    must normalize to the default skin in ``_skin_sig`` just like ``init_skin_from_config``,
    never raising before ``gateway.ready``."""
    from tui_gateway import server, ws as ws_mod

    (tmp_path / "config.yaml").write_text(config_yaml, encoding="utf-8")
    monkeypatch.setattr(server, "_hermes_home", str(tmp_path))
    monkeypatch.setattr(server, "_cfg_cache", None)
    monkeypatch.setattr(server, "_skin_resolution", {})
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 0)

    assert server._skin_sig()[0] == "default"
    skin, etag = server.resolve_skin_with_etag()
    assert skin["name"] == "default"
    assert etag and etag == server.skin_etag(skin)

    sent = []

    class FakeWS:
        scope = {}

        async def accept(self, **_kw):
            pass

        async def send_text(self, line):
            sent.extend(json.loads(part) for part in line.splitlines() if part.strip())

        async def receive_text(self):
            raise ws_mod._WebSocketDisconnect()

        async def close(self, **_kw):
            pass

    asyncio.run(ws_mod.handle_ws(FakeWS(), auth_identity={"user_id": "u"}))
    ready = sent[0]["params"]["payload"]
    assert sent[0]["params"]["type"] == "gateway.ready"
    assert ready["skin"]["name"] == "default"
    assert ready["skin_etag"] == etag


def test_concurrent_skin_resolution_runs_the_resolver_once(tmp_path, monkeypatch):
    """Simultaneous reconnects to an uncached skin serialize lookup-resolve-store so the skin
    engine runs once and every caller shares the same ``(skin, etag)``."""
    import threading
    from tui_gateway import server

    (tmp_path / "config.yaml").write_text("display: {skin: slate}\n", encoding="utf-8")
    monkeypatch.setattr(server, "_hermes_home", str(tmp_path))
    monkeypatch.setattr(server, "_cfg_cache", None)
    monkeypatch.setattr(server, "_skin_resolution", {})

    peers = 4
    first_in_resolve = threading.Event()
    start_peers = threading.Event()
    peers_past_sig = threading.Event()
    release_first = threading.Event()
    state_lock = threading.Lock()
    sig_after_first = 0
    calls = 0
    results: list[tuple[dict, str]] = []
    errors: list[BaseException] = []
    orig_sig = server._skin_sig

    def connecting():
        # The process-wide change watcher, once any earlier test started it, also reads this skin.
        return threading.current_thread().name.startswith("skin-connect")

    def tracked_sig():
        nonlocal sig_after_first
        sig = orig_sig()
        if connecting() and first_in_resolve.is_set():
            with state_lock:
                sig_after_first += 1
                if sig_after_first == peers:
                    peers_past_sig.set()
        return sig

    def slow_resolve():
        nonlocal calls
        with state_lock:
            calls += connecting()
            is_first = connecting() and calls == 1
        if is_first:
            first_in_resolve.set()
            release_first.wait(timeout=5)
        return {"name": "slate", "colors": {"a": "#fff"}}

    monkeypatch.setattr(server, "_skin_sig", tracked_sig)
    monkeypatch.setattr(server, "resolve_skin", slow_resolve)

    def first_worker():
        try:
            results.append(server.resolve_skin_with_etag())
        except BaseException as exc:  # health: allow BLE001 -- re-assert worker failures on the main thread
            errors.append(exc)

    def peer_worker():
        try:
            start_peers.wait(timeout=5)
            results.append(server.resolve_skin_with_etag())
        except BaseException as exc:  # health: allow BLE001 -- re-assert worker failures on the main thread
            errors.append(exc)

    first_thread = threading.Thread(target=first_worker, name="skin-connect-first")
    peer_threads = [threading.Thread(target=peer_worker, name="skin-connect-peer") for _ in range(peers)]
    first_thread.start()
    for t in peer_threads:
        t.start()

    assert first_in_resolve.wait(timeout=5)
    start_peers.set()
    assert peers_past_sig.wait(timeout=5)
    release_first.set()

    for t in (first_thread, *peer_threads):
        t.join(timeout=5)
        assert not t.is_alive()

    assert errors == []
    assert calls == 1
    assert len(results) == 1 + peers
    assert len({etag for _, etag in results}) == 1
    assert all(result == results[0] for result in results)


@pytest.mark.asyncio
async def test_client_hello_routes_sibling_profile_watermarks_without_leaking_launch_profile(tmp_path, monkeypatch):
    """On a host-scoped (multiplexed) connection, session_profiles routes each watermark to its
    sibling authority inside that sibling's owner scope, never leaking a colliding launch-profile
    session's events or open_requests; a profile-bound connection refuses another profile per entry."""
    from gateway import session_hello
    from gateway.session_authorities import async_owner_scope

    seen_scopes = []

    class _SiblingConn:
        def __init__(self, profile_id, windows):
            self.transport = _Transport()
            self.actor = SimpleNamespace(profile_id=profile_id)
            self.authority = SimpleNamespace(profile_id=profile_id, retiring=False, sessions={})
            self._windows = windows
            self._siblings = {}

        def _sibling_for(self, profile):
            if profile == self.actor.profile_id:
                return None
            if profile not in self._siblings:
                raise AuthorityRefusal("profile_mismatch")
            return self._siblings[profile]

        async def events_since(self, ref, params):
            seen_scopes.append((self.actor.profile_id, ref.profile_id, ref.session_id))
            window = self._windows.get(ref.session_id)
            if window is None:
                raise AuthorityRefusal("not_found")
            return window

    # Patch async_owner_scope to record entering the sibling authority without touching real ~/.hermes.
    entered = []
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _fake_scope(authority):
        entered.append(authority.profile_id)
        yield

    monkeypatch.setattr("gateway.session_authorities.async_owner_scope", _fake_scope)

    work_frame = {"type": "message.delta", "session_id": "work-only", "seq": 3, "payload": {"text": "WORK"},
                  "replay_epoch": "epoch-work"}
    work_shared = {"type": "message.delta", "session_id": "shared-id", "seq": 2, "payload": {"text": "WORK_SHARED"},
                   "replay_epoch": "epoch-work-2"}
    launch_conn = _SiblingConn("default", {
        "shared-id": _window(latest=5, open_requests=[
            {"id": "srq-launch", "method": "approval", "params": {"session_id": "shared-id"}}
        ]),
    })
    work_conn = _SiblingConn("work", {
        "work-only": _window([work_frame], latest=3),
        "shared-id": _window([work_shared], latest=2),
    })
    launch_conn._siblings["work"] = work_conn

    result = await session_hello.hello(launch_conn, None, {
        "capabilities": {"server_requests": True},
        "watermarks": {"work-only": 2, "shared-id": 1, "denied": 0},
        "session_profiles": {"work-only": "work", "shared-id": "work", "denied": "other"},
    })
    by_id = {w["session_id"]: w for w in result["per_session_replay"]}
    assert by_id["work-only"]["error"] is None
    assert by_id["work-only"]["events"] == [work_frame]
    assert by_id["shared-id"]["error"] is None
    assert by_id["shared-id"]["events"] == [work_shared]
    assert result["open_requests"] == []  # launch-profile open_request must NOT leak
    assert by_id["denied"]["error"] == "profile_mismatch"
    assert entered == ["work", "work"]
    assert seen_scopes == [("work", "work", "work-only"), ("work", "work", "shared-id")]
    _ = async_owner_scope


@pytest.mark.asyncio
async def test_client_hello_rejects_oversized_watermarks_before_running_events_since(tmp_path, monkeypatch):
    """More than MAX_HELLO_SESSIONS watermarks must refuse with 4001 invalid_params before
    applying capabilities or running a single events_since call."""
    from tests.tui_gateway.test_client_identity_hello import _hello_connection
    from tui_gateway import server_requests
    from tui_gateway.contracts.canonical_hello import MAX_HELLO_SESSIONS

    conn, connection, peer = await _hello_connection(tmp_path, monkeypatch)
    calls = []
    orig = connection.events_since

    async def _counting(ref, params):
        calls.append(ref.session_id)
        return await orig(ref, params)

    monkeypatch.setattr(connection, "events_since", _counting)
    try:
        oversized = {f"s{i}": 0 for i in range(MAX_HELLO_SESSIONS + 1)}
        refused = await _request(connection, peer, 1, "client.hello", {
            "capabilities": {"server_requests": True},
            "watermarks": oversized,
        })
        assert refused["error"]["code"] == 4001, refused
        assert calls == []
        assert peer not in server_requests._answering_clients

        # Negative replay_budget_bytes must likewise refuse before applying capabilities.
        bad_budget = await _request(connection, peer, 2, "client.hello", {
            "capabilities": {"client": {"name": "hermes-webapp"}, "server_requests": True},
            "replay_budget_bytes": -1,
        })
        assert bad_budget["error"]["code"] == 4001, bad_budget
        assert peer not in server_requests._answering_clients
        assert getattr(peer, "client_identity", None) is None

        # Zero replay_budget_bytes is valid (asks whether anything is waiting without sending events).
        zero_budget = await _request(connection, peer, 3, "client.hello", {
            "capabilities": {"client": {"name": "hermes-webapp"}},
            "replay_budget_bytes": 0,
        })
        assert "result" in zero_budget, zero_budget
    finally:
        server_requests.forget(peer)
        await connection.close()
        await conn.connection.close()
