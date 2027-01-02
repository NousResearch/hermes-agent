"""The shared gateway's skin watcher repaints each attached TUI with ITS profile's skin.

Main ran one gateway process per profile, so ``hermes -p work --tui`` only ever saw the work home's
``display.skin``. A multiplexed gateway has one watcher thread (no profile override) for every peer:
it must not push the launch home's skin onto a work-profile TUI, and a work-profile skin switch made
outside the TUI (``hermes -p work config set display.skin …``) must still repaint that TUI.
"""
from __future__ import annotations

import os

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override


class _Peer:
    def __init__(self, skin_home=None, *, host_scoped=False):
        self.frames: list[dict] = []
        self.host_scoped = host_scoped
        if skin_home is not None:
            self.skin_home = skin_home

    def write(self, obj):
        self.frames.append(obj)
        return True

    def close(self):
        pass


def _skins(peer):
    return [f["params"]["payload"]["name"] for f in peer.frames if f["params"]["type"] == "skin.changed"]


def _write_skin(home, name):
    # Atomic replace, like the real config writers: skin names share lengths (ares/mono), and an
    # in-place same-size rewrite inside one coarse kernel timestamp tick keeps (mtime, size, ino,
    # ctime), so the server's raw-config cache would serve the previous skin.
    tmp = home / "config.yaml.tmp"
    tmp.write_text(f"display:\n  skin: {name}\n", encoding="utf-8")
    os.replace(tmp, home / "config.yaml")


@pytest.fixture
def homes(tmp_path, monkeypatch):
    from tui_gateway import server
    default, work = tmp_path / "default", tmp_path / "default" / "profiles" / "work"
    work.mkdir(parents=True)
    _write_skin(default, "default")
    _write_skin(work, "ares")
    monkeypatch.setattr(server, "_hermes_home", default)
    monkeypatch.setattr(server, "_last_skin_sig", None, raising=False)
    monkeypatch.setattr(server, "_skin_sig_by_home", {}, raising=False)
    server._cfg_cache = server._cfg_sig = server._cfg_path = None
    yield server, default, work
    server._live_transports.clear()


def _under(home, fn):
    token = set_hermes_home_override(str(home))
    try:
        return fn()
    finally:
        reset_hermes_home_override(token)


def test_watcher_never_pushes_the_launch_home_skin_onto_a_profile_tui(homes):
    server, _default, work = homes
    peer = _Peer(skin_home=str(work))
    server.register_live_transport(peer)
    # The first attach seeds the baseline inside the work connection's scope (ws.handle_ws).
    _under(work, server._note_skin_broadcast)

    server._broadcast_skin_if_changed()  # the watcher thread: no override

    assert _skins(peer) == []


def test_a_first_socket_scoped_to_a_profile_does_not_announce_the_launch_skin(homes, monkeypatch):
    """The watcher starts in the first socket's scope. A host tab got the launch skin with its ready:
    a "change" to it on the first tick made Desktop save the stock theme over every agent's skin."""
    server, default, work = homes
    monkeypatch.setattr(server, "_skin_watcher_started", False)
    monkeypatch.setattr(server.threading, "Thread", lambda *a, **k: type("T", (), {"start": lambda self: None})())
    tab = _Peer(host_scoped=True)
    server.register_live_transport(tab)
    _under(work, server._ensure_skin_watcher)

    server._broadcast_skin_if_changed()
    assert _skins(tab) == []

    _write_skin(default, "slate")
    server._broadcast_skin_if_changed()
    assert _skins(tab) == ["slate"]


def test_a_launch_switch_between_a_profile_tabs_ready_and_the_watcher_start_is_sent(homes, monkeypatch):
    server, default, work = homes
    monkeypatch.setattr(server, "_skin_watcher_started", False)
    monkeypatch.setattr(server, "_served_skin_roots", lambda: [default, work])
    monkeypatch.setattr(server.threading, "Thread", lambda *a, **k: type("T", (), {"start": lambda self: None})())
    _under(work, server.resolve_served_profile_skins)  # the ready, in the ticket's scope
    _write_skin(default, "slate")
    tab = _Peer(host_scoped=True)
    server.register_live_transport(tab)
    _under(work, server._ensure_skin_watcher)

    server._broadcast_skin_if_changed()
    assert _skins(tab) == ["slate"]


def test_profile_skin_switch_repaints_only_that_profiles_tui(homes):
    server, default, work = homes
    work_peer, default_peer = _Peer(skin_home=str(work)), _Peer()
    server.register_live_transport(work_peer)
    server.register_live_transport(default_peer)
    server._note_skin_broadcast()
    server._broadcast_skin_if_changed()  # seeds the work home's baseline without a repaint

    _write_skin(work, "mono")
    server._broadcast_skin_if_changed()
    assert _skins(work_peer) == ["mono"]
    assert _skins(default_peer) == []

    _write_skin(default, "slate")
    server._broadcast_skin_if_changed()
    assert _skins(default_peer) == ["slate"]
    assert _skins(work_peer) == ["mono"]


def test_owner_skin_rpc_baseline_is_per_profile(homes):
    """``/skin`` on the work owner records the work baseline; the launch home's stays put."""
    server, _default, work = homes
    peer = _Peer(skin_home=str(work))
    server.register_live_transport(peer)
    server._note_skin_broadcast()
    _under(work, server._note_skin_broadcast)
    _write_skin(work, "mono")
    _under(work, server._note_skin_broadcast)  # the owner broadcast mono itself

    server._broadcast_skin_if_changed()

    assert _skins(peer) == []


def _write_custom_skin(home, name, *, bg="#262335", accent="#ff7edb", css=":root { --portal-skin-window: #1c1528; }"):
    skins_dir = home / "skins"
    skins_dir.mkdir(parents=True, exist_ok=True)
    (skins_dir / f"{name}.yaml").write_text(
        f"name: {name}\n"
        f"description: Custom {name}\n"
        f"colors:\n"
        f"  background: '{bg}'\n"
        f"  ui_accent: '{accent}'\n"
        f"  banner_text: '#f4eee4'\n"
        f"customCSS: |\n"
        f"  {css}\n",
        encoding="utf-8",
    )


def _skin_events(peer):
    return [f["params"]["payload"] for f in peer.frames if f["params"]["type"] == "skin.changed"]


def test_host_scoped_peer_receives_served_secondary_profile_skin_tagged_with_profile(homes, monkeypatch):
    """Shared-primary Desktop/Webapp sockets (host_scoped=True) receive profile-tagged skin.changed
    events for both served secondary profiles and the launch home; profile-bound TUIs stay isolated."""
    server, default, work = homes
    monkeypatch.setattr(server, "_served_profile_homes", {work})
    server._reset_change_notice_state()

    host_peer = _Peer(host_scoped=True)
    work_peer = _Peer(skin_home=str(work))
    default_peer = _Peer()
    server.resolve_served_profile_skins()  # the host tab's gateway.ready, before it registers
    for peer in (host_peer, work_peer, default_peer):
        server.register_live_transport(peer)

    server._note_skin_broadcast()
    server._broadcast_skin_if_changed()

    _write_custom_skin(work, "synthwave-84")
    _write_skin(work, "synthwave-84")
    server._broadcast_skin_if_changed()

    assert [(p["profile"], p["name"]) for p in _skin_events(host_peer)] == [("work", "synthwave-84")]
    assert _skin_events(host_peer)[0]["colors"]["background"] == "#262335"
    assert "--portal-skin-window" in _skin_events(host_peer)[0].get("customCSS", "")
    assert _skins(work_peer) == ["synthwave-84"]
    assert _skins(default_peer) == []

    _write_skin(default, "slate")
    server._broadcast_skin_if_changed()

    assert [(p["profile"], p["name"]) for p in _skin_events(host_peer)] == [
        ("work", "synthwave-84"),
        ("default", "slate"),
    ]
    assert _skins(default_peer) == ["slate"]
    assert _skins(work_peer) == ["synthwave-84"]


def _cold_multiplexed_gateway(server, monkeypatch, *homes):
    """A multiplexed gateway right after startup: its runner serves *homes*, and no legacy RPC has
    named a profile yet, so the TUI's lazily filled ``_served_profile_homes`` is still empty."""
    from types import SimpleNamespace

    monkeypatch.setattr(server, "_served_profile_homes", set())
    monkeypatch.setattr("gateway.run_api._ACTIVE_RUNNER", SimpleNamespace(
        _served_profile_homes={home.name: home for home in homes}))
    server._reset_change_notice_state()


def test_a_cold_multiplexed_gateway_watches_every_served_profile_for_host_tabs(homes, monkeypatch):
    server, default, work = homes
    _cold_multiplexed_gateway(server, monkeypatch, default, work)
    host_peer = _Peer(host_scoped=True)
    server.resolve_served_profile_skins()  # the host tab's gateway.ready, before it registers
    server.register_live_transport(host_peer)
    server._note_skin_broadcast()
    server._broadcast_skin_if_changed()

    _write_skin(work, "mono")
    server._broadcast_skin_if_changed()

    assert [(p["profile"], p["name"]) for p in _skin_events(host_peer)] == [("work", "mono")]


def test_a_newly_served_profile_seen_first_by_a_connecting_tab_reaches_the_open_tabs(homes, monkeypatch):
    """A second tab whose ready runs before the next tick is the first to see a newly served profile: it
    seeds the shared baseline, so the tick that follows sees no change and the open tab hears from the
    ready instead, once."""
    server, default, work = homes
    _cold_multiplexed_gateway(server, monkeypatch, default)
    open_tab = _Peer(host_scoped=True)
    server.resolve_served_profile_skins()
    server.register_live_transport(open_tab)
    server._note_skin_broadcast()
    server._broadcast_skin_if_changed()

    _write_custom_skin(work, "synthwave-84")
    _write_skin(work, "synthwave-84")
    _cold_multiplexed_gateway(server, monkeypatch, default, work)
    second_ready = server.resolve_served_profile_skins()
    second_tab = _Peer(host_scoped=True)
    server.register_live_transport(second_tab)
    server._broadcast_skin_if_changed()

    assert set(second_ready) == {"work"}
    assert [(p["profile"], p["name"]) for p in _skin_events(open_tab)] == [("work", "synthwave-84")]
    assert _skin_events(second_tab) == []


def test_a_secondary_ticket_tab_never_gets_its_own_skin_twice(homes, monkeypatch):
    """A tab whose ticket names work got work's skin as its ready's ``skin``; the next tick must not
    send it again as ``skin.changed``, which the client takes as an activation over a saved pick."""
    server, default, work = homes
    _write_custom_skin(work, "synthwave-84")
    _write_skin(work, "synthwave-84")
    _cold_multiplexed_gateway(server, monkeypatch, default, work)
    server.register_live_transport(_Peer())  # a launch-home TUI already runs the watcher
    server._note_skin_broadcast()
    server._broadcast_skin_if_changed()

    tab = _Peer(skin_home=str(work), host_scoped=True)
    assert _under(work, server.resolve_served_profile_skins) == {}  # its ready, in the ticket's scope
    server.register_live_transport(tab)
    server._broadcast_skin_if_changed()

    assert _skin_events(tab) == []


def test_warm_skin_ticks_resolve_no_paths(homes, monkeypatch):
    """The 0.5 s tick must not re-run ``Path.resolve()`` for unchanged served homes (#165013; the
    shared-home path is pinned in test_change_watcher_idle_cpu)."""
    from pathlib import Path

    server, default, work = homes
    _cold_multiplexed_gateway(server, monkeypatch, default, work)
    server.register_live_transport(_Peer(host_scoped=True))
    server.register_live_transport(_Peer(skin_home=str(work)))
    server._note_skin_broadcast()
    server.resolve_served_profile_skins()
    server._broadcast_skin_if_changed()

    calls = 0
    real_resolve = Path.resolve

    def counting_resolve(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", counting_resolve)
    for _ in range(5):
        server._broadcast_skin_if_changed()

    assert calls == 0


def test_a_profile_served_after_a_host_tab_connected_reaches_it(homes, monkeypatch):
    """A profile first served after a tab's ``gateway.ready`` (created or cloned with its own skin) was
    never in that tab's list: the watcher's first sight of it pushes its off-stock skin to host tabs,
    and stays silent for profile-bound peers, which got it on attach."""
    server, default, work = homes
    _cold_multiplexed_gateway(server, monkeypatch, default)
    host_peer, work_peer = _Peer(host_scoped=True), _Peer(skin_home=str(work))
    server.register_live_transport(host_peer)
    server.register_live_transport(work_peer)
    server._note_skin_broadcast()

    _write_custom_skin(work, "synthwave-84")
    _write_skin(work, "synthwave-84")
    _cold_multiplexed_gateway(server, monkeypatch, default, work)  # the runner starts serving work
    server._broadcast_skin_if_changed()

    assert [(p["profile"], p["name"]) for p in _skin_events(host_peer)] == [("work", "synthwave-84")]
    assert _skins(work_peer) == []


def test_host_scoped_tab_bound_to_a_secondary_still_follows_every_profile(homes, monkeypatch):
    """A Webapp tab whose ticket names ``work`` is host-scoped AND carries ``skin_home=work``
    (``chat_ws`` grants host scope, ``ws.handle_ws`` sets the skin home): it must get the tagged
    copy of every profile's change, not only work's untagged one."""
    server, default, work = homes
    monkeypatch.setattr(server, "_served_profile_homes", {work})
    server._reset_change_notice_state()
    tab = _Peer(skin_home=str(work), host_scoped=True)
    server.resolve_served_profile_skins()  # the host tab's gateway.ready, before it registers
    server.register_live_transport(tab)
    server._note_skin_broadcast()
    server._broadcast_skin_if_changed()

    _write_skin(work, "mono")
    server._broadcast_skin_if_changed()
    _write_skin(default, "slate")
    server._broadcast_skin_if_changed()

    assert [(p.get("profile"), p["name"]) for p in _skin_events(tab)] == [("work", "mono"), ("default", "slate")]


def test_resolve_served_profile_skins_returns_non_default_skins_and_seeds_watcher_baseline(homes, monkeypatch):
    """Connect-time resolution returns non-default served sibling skins and seeds watcher baselines
    so a switch right after connect is never swallowed as a first-sight seed."""
    server, default, work = homes
    idle = default / "profiles" / "idle"
    idle.mkdir(parents=True)
    _write_skin(idle, "default")
    _write_custom_skin(work, "synthwave-84")
    _write_skin(work, "synthwave-84")
    monkeypatch.setattr(server, "_served_profile_homes", {work, idle})
    server._reset_change_notice_state()

    served = server.resolve_served_profile_skins()
    assert set(served.keys()) == {"work"}
    assert served["work"]["name"] == "synthwave-84"
    assert served["work"]["profile"] == "work"
    assert served["work"]["colors"]["ui_accent"] == "#ff7edb"

    host_peer = _Peer(host_scoped=True)
    server.register_live_transport(host_peer)
    server._note_skin_broadcast()

    # Switch BOTH profiles before the very first watcher tick: neither change may be dropped.
    _write_skin(idle, "mono")
    _write_skin(work, "slate")
    server._broadcast_skin_if_changed()

    seen = {(p["profile"], p["name"]) for p in _skin_events(host_peer)}
    assert seen == {("idle", "mono"), ("work", "slate")}


def test_owner_skin_rpc_broadcast_updates_secondary_baseline_and_reaches_host_scoped_peers(homes, monkeypatch):
    """Running config.set skin on a secondary profile records THAT profile's watcher baseline
    (never clobbering default's) and repaints session-less host-scoped peers with profile tag."""
    import asyncio
    from types import SimpleNamespace
    from gateway.session_tui_config import _broadcast_skin

    server, default, work = homes
    monkeypatch.setattr(server, "_served_profile_homes", {work})
    server._reset_change_notice_state()

    host_peer = _Peer(host_scoped=True)
    default_peer = _Peer()
    server.resolve_served_profile_skins()  # the host tab's gateway.ready, before it registers
    server.register_live_transport(host_peer)
    server.register_live_transport(default_peer)
    server._note_skin_broadcast()
    server._broadcast_skin_if_changed()

    _write_skin(default, "slate")  # unbroadcast change on default
    _write_custom_skin(work, "synthwave-84")
    _write_skin(work, "synthwave-84")

    connection = SimpleNamespace(authority=SimpleNamespace(profile_id=str(work), sessions={}))
    asyncio.run(_broadcast_skin(connection))

    # Session-less host-scoped peer got work's synthwave-84 immediately with profile="work".
    assert [(p["profile"], p["name"]) for p in _skin_events(host_peer)] == [("work", "synthwave-84")]
    assert _skins(default_peer) == []

    # Next watcher tick must NOT re-emit work (baseline was recorded for work), and MUST still
    # detect default's pending switch to slate (default's baseline was NOT clobbered).
    server._broadcast_skin_if_changed()
    assert [(p["profile"], p["name"]) for p in _skin_events(host_peer)] == [
        ("work", "synthwave-84"),
        ("default", "slate"),
    ]
    assert _skins(default_peer) == ["slate"]


def test_owner_skin_rpc_in_the_owner_scope_repaints_that_profiles_peers_only(homes, monkeypatch):
    """``config.set skin`` runs inside ``AuthorityConnection.dispatch``'s ``async_owner_scope``, where
    the scope's home is the writing profile's, not the launch home: a work write must reach work's
    session-less TUI and never launch-home TUIs."""
    import asyncio
    from types import SimpleNamespace
    from gateway.session_authorities import async_owner_scope
    from gateway.session_tui_config import _broadcast_skin

    server, default, work = homes
    monkeypatch.setattr(server, "_served_profile_homes", {work})
    server._reset_change_notice_state()
    host_peer, work_peer, default_peer = _Peer(host_scoped=True), _Peer(skin_home=str(work)), _Peer()
    server.resolve_served_profile_skins()  # the host tab's gateway.ready, before it registers
    for peer in (host_peer, work_peer, default_peer):
        server.register_live_transport(peer)
    server._note_skin_broadcast()
    server._broadcast_skin_if_changed()

    _write_custom_skin(work, "synthwave-84")
    _write_skin(work, "synthwave-84")
    authority = SimpleNamespace(profile_id=str(work), sessions={},
                                runner=SimpleNamespace(config=SimpleNamespace(multiplex_profiles=True)))

    async def dispatch():
        async with async_owner_scope(authority):
            await _broadcast_skin(SimpleNamespace(authority=authority))

    asyncio.run(dispatch())

    assert _skins(default_peer) == []
    assert _skins(work_peer) == ["synthwave-84"]
    assert [(p["profile"], p["name"]) for p in _skin_events(host_peer)] == [("work", "synthwave-84")]

    # The launch profile's own write takes the same delivery path as the watcher's launch repaint.
    _write_skin(default, "slate")
    authority.profile_id = str(default)
    asyncio.run(dispatch())

    assert _skins(default_peer) == ["slate"]
    assert _skins(work_peer) == ["synthwave-84"]
    assert [(p["profile"], p["name"]) for p in _skin_events(host_peer)][-1] == ("default", "slate")


def test_watcher_prune_survives_a_baseline_seeded_mid_walk(homes, tmp_path):
    """Connect and ``config.set skin`` workers seed ``_skin_sig_by_home`` while the watcher thread
    prunes it. The window is too tight to hit by timing, so a stale key's hash lands the insert
    between two steps of the prune's walk; over a snapshot taken first it is harmless."""
    server, _default, _work = homes
    baselines = server._skin_sig_by_home

    class _SeedsOnHash(str):
        armed = False

        def __hash__(self):
            if _SeedsOnHash.armed:
                _SeedsOnHash.armed = False
                baselines[str(tmp_path / "late")] = ("late", None)
            return str.__hash__(self)

    stale = _SeedsOnHash(str(tmp_path / "gone"))
    baselines[stale] = ("gone", None)
    _SeedsOnHash.armed = True

    server._broadcast_skin_if_changed()

    assert stale not in baselines


def test_a_failing_skin_pass_does_not_end_the_watcher_thread(monkeypatch):
    """Every push (skin, sessions, groups, ...) runs on the one watcher thread: a skin pass that
    raises must cost one pass, not the thread."""
    from types import SimpleNamespace
    from tui_gateway import server

    passes = []

    def boom():
        passes.append(1)
        if len(passes) >= 3:
            raise SystemExit  # end the test's loop only after two raising passes were survived
        raise RuntimeError("dictionary changed size during iteration")

    started = []
    monkeypatch.setattr(server, "_skin_watcher_started", False)
    monkeypatch.setattr(server, "_note_skin_broadcast", lambda: None)
    monkeypatch.setattr(server, "_broadcast_skin_if_changed", boom)
    monkeypatch.setattr(server, "_broadcast_watched_changes", lambda **_k: None)
    monkeypatch.setattr(server, "_wake_room_drivers", lambda: None)
    monkeypatch.setattr(server.time, "sleep", lambda _s: None)
    monkeypatch.setattr(server.threading, "Thread", lambda target, **_k: SimpleNamespace(
        start=lambda: started.append(target)))
    server._ensure_skin_watcher()
    with pytest.raises(SystemExit):
        started[0]()
    assert len(passes) == 3


def test_ws_gateway_ready_includes_profile_skins_only_for_host_scoped_sockets(homes, monkeypatch):
    """Host-scoped WS connections receive skin_profile + served profile_skins on gateway.ready
    and mark transport.host_scoped=True; profile-bound sockets omit profile_skins."""
    import asyncio
    import json
    from types import SimpleNamespace
    from tui_gateway import ws as ws_mod

    server, default, work = homes
    _write_custom_skin(work, "synthwave-84")
    _write_skin(work, "synthwave-84")
    _cold_multiplexed_gateway(server, monkeypatch, default, work)
    monkeypatch.setattr(server, "_ensure_skin_watcher", lambda: None)  # the test ticks by hand

    def connect(profile_scope, home=default):
        transports = []
        orig_cls = ws_mod.WSTransport

        def capture(*args, **kwargs):
            t = orig_cls(*args, **kwargs)
            transports.append(t)
            return t

        monkeypatch.setattr(ws_mod, "WSTransport", capture)
        sent = []

        class FakeWS:
            scope = {
                "hermes.session_authority": SimpleNamespace(
                    profile_id=str(home), instance_id="inst-1", events={}
                )
            }

            async def accept(self, **_kw):
                pass

            async def send_text(self, line):
                sent.extend(json.loads(part) for part in line.splitlines() if part.strip())

            async def receive_text(self):
                raise ws_mod._WebSocketDisconnect()

            async def close(self, **_kw):
                pass

        # chat_ws runs a ticket-bound tab inside its profile's owner scope.
        token = set_hermes_home_override(str(home))
        try:
            asyncio.run(ws_mod.handle_ws(FakeWS(), auth_identity={"user_id": "u", "profile_scope": profile_scope}))
        finally:
            reset_hermes_home_override(token)
        return sent[0]["params"]["payload"], transports[0]

    host_ready, host_transport = connect("host")
    assert host_transport.host_scoped is True
    assert host_ready.get("skin_profile") == "default"
    assert set((host_ready.get("profile_skins") or {}).keys()) == {"work"}
    assert host_ready["profile_skins"]["work"]["name"] == "synthwave-84"
    assert host_ready["profile_skins"]["work"]["profile"] == "work"

    profile_ready, profile_transport = connect("profile")
    assert profile_transport.host_scoped is False
    assert "profile_skins" not in profile_ready
    assert "skin_profile" not in profile_ready

    # The host-scoped list is the complete set: once work is back on the stock skin, a reconnect
    # says so with an empty map, so the client drops the skin it remembered for work.
    _write_skin(work, "default")
    stock_ready, _transport = connect("host")
    assert stock_ready.get("profile_skins") == {}

    # A Webapp tab whose ticket names work: its ``skin`` is work's, so the list carries the launch
    # profile's off-stock skin instead.
    _write_skin(default, "slate")
    tab_ready, _transport = connect("host", home=work)
    assert tab_ready.get("skin_profile") == "work"
    assert {name: skin["name"] for name, skin in tab_ready["profile_skins"].items()} == {"default": "slate"}

    # Work switches skin while a work tab's handshake reads it (inside the snapshot, between its
    # signature and the skin read; right after the snapshot; inside the served-profile scan): the tab
    # ends on the new skin and hears it once, either in its ready (no repeat) or from the next tick
    # after a ready that had the old one.
    for race_point, switch_first in (("resolve_skin", True), ("resolve_skin_snapshot", False),
                                     ("resolve_skin_with_etag", False)):
        server._live_transports.clear()
        server._skin_sig_by_home.clear()
        _write_skin(work, "mono")
        server._broadcast_skin_if_changed()  # settle the launch home
        real_resolve = getattr(server, race_point)
        switched = []

        def switch_once(switched=switched):
            if not switched and str(server._watcher_home()) == str(work):
                switched.append(True)
                _write_skin(work, "slate")

        def raced(*args, real_resolve=real_resolve, switch_first=switch_first, switch_once=switch_once):
            if switch_first:
                switch_once()
            snapshot = real_resolve(*args)
            switch_once()
            return snapshot

        with monkeypatch.context() as race:
            race.setattr(server, race_point, raced)
            raced_ready, _transport = connect("host", home=work)
        tab = _Peer(skin_home=str(work), host_scoped=True)  # the connected tab, as the watcher sees it
        server.register_live_transport(tab)
        server._broadcast_skin_if_changed()
        pushed = [(p["profile"], p["name"]) for p in _skin_events(tab)]
        assert switched, race_point
        assert (raced_ready["skin"]["name"], pushed) in [("mono", [("work", "slate")]), ("slate", [])], race_point


def test_resolve_served_profile_skins_seeds_sibling_baseline_from_same_snapshot(homes, monkeypatch):
    """A sibling profile switching skins while a default-scoped tab resolves ``profile_skins`` must
    not seed the old signature while returning the new skin (causing the next tick to repeat it)."""
    server, default, work = homes
    _write_skin(work, "mono")
    _cold_multiplexed_gateway(server, monkeypatch, default, work)
    server._note_skin_broadcast()

    real_resolve = server.resolve_skin
    switched = []

    def switch_before_read():
        if not switched and str(server._watcher_home()) == str(work):
            switched.append(True)
            _write_skin(work, "slate")
        return real_resolve()

    with monkeypatch.context() as race:
        race.setattr(server, "resolve_skin", switch_before_read)
        served = server.resolve_served_profile_skins()

    tab = _Peer(host_scoped=True)
    server.register_live_transport(tab)
    server._broadcast_skin_if_changed()
    pushed = [(p["profile"], p["name"]) for p in _skin_events(tab)]
    assert switched
    assert (served["work"]["name"], pushed) in [("mono", [("work", "slate")]), ("slate", [])]


def test_skin_baseline_matches_across_symlinked_and_resolved_profile_paths(homes, tmp_path, monkeypatch):
    """A profile home reached through a symlink (e.g. macOS /var vs /private/var) shares one
    watcher baseline across ready seeding, watcher ticks, and config.set ``_note_skin_broadcast``."""
    server, default, work = homes
    _write_skin(work, "mono")
    link = tmp_path / "home_link"
    link.symlink_to(default)
    work_via_link = link / "profiles" / "work"
    work_resolved = work.resolve()
    _cold_multiplexed_gateway(server, monkeypatch, default, work_resolved)
    server._note_skin_broadcast()

    served = server.resolve_served_profile_skins()
    assert served["work"]["name"] == "mono"

    host_tab = _Peer(host_scoped=True)
    work_tui = _Peer(skin_home=str(work_via_link))
    server.register_live_transport(host_tab)
    server.register_live_transport(work_tui)

    # Idle tick with no change must not fire a spurious skin.changed to host tabs.
    server._broadcast_skin_if_changed()
    assert _skin_events(host_tab) == []

    # config.set writes under the resolved home and calls _note_skin_broadcast; the next tick must
    # not re-broadcast to either the host tab or the symlink-bound TUI.
    _write_skin(work, "slate")
    _under(work_resolved, server._note_skin_broadcast)
    server._broadcast_skin_if_changed()
    assert _skin_events(host_tab) == []
    assert _skins(work_tui) == []


def test_resolve_served_profile_skins_includes_default_skin_with_custom_css(homes, monkeypatch):
    """A sibling on the ``default`` skin with a user ``default.yaml`` carrying ``customCSS`` is
    off-stock and must be included in ``profile_skins``."""
    server, default, work = homes
    _write_custom_skin(work, "default", css=".work-stock { color: red; }")
    _write_skin(work, "default")
    _cold_multiplexed_gateway(server, monkeypatch, default, work)

    served = server.resolve_served_profile_skins()
    assert set(served) == {"work"}
    assert served["work"]["name"] == "default"
    assert ".work-stock" in served["work"].get("customCSS", "")


def test_a_skin_that_never_settles_during_a_ready_read_reaches_the_tab_on_the_next_tick(homes, monkeypatch):
    """Every read of the ready's snapshot saw the skin move (mono/slate flips), so it carries the last
    body read. The next tick must bring the tab to the skin current then, even when that is mono again:
    built-ins have no file, so mono's signature is the one the first read saw."""
    server, default, work = homes
    _write_skin(work, "mono")
    _cold_multiplexed_gateway(server, monkeypatch, default, work)
    server._note_skin_broadcast()
    real_resolve = server.resolve_skin
    flips = iter(["slate", "mono", "slate"])

    def flip_then_read():
        if str(server._watcher_home()) == str(work) and (name := next(flips, None)):
            _write_skin(work, name)
        return real_resolve()

    with monkeypatch.context() as race:
        race.setattr(server, "resolve_skin", flip_then_read)
        served = server.resolve_served_profile_skins()
    _write_skin(work, "mono")
    tab = _Peer(host_scoped=True)
    server.register_live_transport(tab)
    server._broadcast_skin_if_changed()

    assert served["work"]["name"] == "slate"
    assert [(p["profile"], p["name"]) for p in _skin_events(tab)] == [("work", "mono")]
