"""Shared-screen display RPC and watcher invariants."""

from __future__ import annotations

import asyncio
import threading

import pytest

from bots.desktop import lease
from tests.bot_desktop_lease import reset_lease
from tui_gateway import methods_display_watch as watch


@pytest.fixture
def clean_lease():
    reset_lease()
    yield lease
    reset_lease()


def _bind_pair(tmp_path):
    a, b = tmp_path / "profile-a", tmp_path / "profile-b"
    a.mkdir()
    b.mkdir()
    lease.bind_screen("fake", "vm:shared", profile_key=str(a))
    lease.bind_screen("fake", "vm:shared", profile_key=str(b))
    return a, b


def test_takeover_by_second_profile_closes_first_viewer_gate(tmp_path, clean_lease):
    from hermes_cli.web_routers.display import _apply_lease_to_viewer

    a, b = _bind_pair(tmp_path)
    assert lease.same_screen(str(a), str(b))
    held = {"ever": True}
    gate = {"input": True}
    taken = lease.acquire("viewer-b", profile_key=str(b))

    assert _apply_lease_to_viewer(held, gate, taken, "viewer-a") is True
    assert gate["input"] is False


def test_watcher_and_listener_first_claim_one_shared_change_in_either_order(monkeypatch):
    for index, order in enumerate(("listener-first", "watcher-first")):
        key = f"pair-{index}"
        monkeypatch.delitem(watch._lease_epochs, key, raising=False)
        events = []
        watch._claim_lease_epoch(key, "shared-path", 7)
        claim = lambda origin: watch._claim_lease_epoch(
            key, "shared-path", 8, local_change=origin == "listener", emit=lambda: events.append(origin))
        first = order.split("-")[0]
        claim(first)
        claim("watcher" if order == "listener-first" else "listener")
        assert events == [first]


def test_watcher_claim_announces_new_record_even_when_epoch_is_unchanged(monkeypatch):
    key = "moved-profile"
    monkeypatch.setitem(watch._lease_epochs, key, ("old-record", 12))
    events = []

    watch._claim_lease_epoch(key, "new-record", 12, emit=lambda: events.append("lease"))
    watch._claim_lease_epoch(key, "new-record", 12, emit=lambda: events.append("duplicate"))

    assert events == ["lease"]


@pytest.mark.asyncio
async def test_cross_process_watch_reread_is_off_loop_and_closes_with_control_taken(monkeypatch):
    from hermes_cli.web_routers.display import _watch_eviction

    calls = []
    evicted = asyncio.Event()
    main_thread = threading.get_ident()
    loop = asyncio.get_running_loop()
    real_to_thread = asyncio.to_thread

    class Socket:
        def __init__(self):
            self.closed = []

        async def close(self, *, code, reason):
            self.closed.append((code, reason))

    async def in_thread(fn):
        calls.append("to_thread")
        await real_to_thread(fn)

    def refresh():
        calls.append("lease-reread")
        calls.append(threading.get_ident())
        loop.call_soon_threadsafe(evicted.set)

    socket = Socket()
    monkeypatch.setattr(asyncio, "to_thread", in_thread)

    await _watch_eviction(socket, evicted, refresh)

    assert calls[:2] == ["to_thread", "lease-reread"]
    assert calls[2] != main_thread
    assert socket.closed == [(4000, "control-taken")]


def test_thumbnail_suppresses_picture_when_record_moves_without_epoch_change(monkeypatch, clean_lease):
    """Fails if thumbnail safety compares only epochs and ignores a binding's record path."""
    from bots.desktop import runtime, thumbnail
    from tui_gateway import server

    paths = iter(("record-x", "record-y"))
    monkeypatch.setattr(runtime, "screen_provider", lambda: None)
    monkeypatch.setattr(lease, "lease_path", lambda profile_key=None: next(paths))
    monkeypatch.setattr(lease, "get", lambda profile_key=None: lease.Lease(epoch=9))
    monkeypatch.setattr(thumbnail, "thumbnail_data_url", lambda: "data:image/jpeg;base64,frame")

    response = server.handle_request({"jsonrpc": "2.0", "id": 4, "method": "display.thumbnail", "params": {}})

    assert response["result"] == {"data_url": None, "suppressed": "human_has_control"}


def test_release_and_status_work_when_provider_is_broken(monkeypatch, clean_lease):
    from bots.desktop import runtime
    from bots.desktop.runtime import DesktopStatus
    from tui_gateway import server

    lease.acquire("viewer-x")
    monkeypatch.setattr(runtime, "screen_provider", lambda: (_ for _ in ()).throw(RuntimeError("provider down")))
    monkeypatch.setattr(runtime, "status", lambda: DesktopStatus(
        profile="default", supported=False, installed=False, missing=[], running=False, pid=None,
        display=None, socket=None, geometry="", install_command=None, browser=None))

    status = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "display.status", "params": {}})["result"]
    released = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "display.lease.release",
                                      "params": {"force": True}})["result"]

    assert status["lease"]["holder"] == lease.HUMAN
    assert "provider down" in status["blocker"]
    assert released["lease"]["holder"] == lease.AGENT


def test_stop_rpc_and_cli_refuse_shared_takeover_then_force_hands_back(monkeypatch, tmp_path, clean_lease):
    import argparse
    from bots.desktop import runtime
    from bots.desktop.runtime import DesktopStatus
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from hermes_cli.subcommands.computer_use_screen import build_screen_parser
    from tui_gateway import server

    a, b = _bind_pair(tmp_path)
    lease.acquire("viewer-b", profile_key=str(b))
    monkeypatch.setattr(runtime, "screen_provider", lambda: (object(), str(a)))
    monkeypatch.setattr(runtime, "status", lambda: DesktopStatus(
        profile="profile-a", supported=True, installed=True, missing=[], running=True, pid=1,
        display=":88", socket=None, geometry="", install_command=None, browser=None))
    stops = []
    monkeypatch.setattr(runtime, "stop", lambda: stops.append(lease.get(profile_key=str(a)).holder) or True)
    token = set_hermes_home_override(a)
    try:
        refused = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "display.stop", "params": {}})
        assert "error" in refused and not stops
        forced = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "display.stop", "params": {"force": True}})
        assert forced["result"]["stopped"] is True and stops == [lease.AGENT]
        assert lease.get(profile_key=str(a)).holder == lease.AGENT

        stops.clear()
        lease.acquire("viewer-b", profile_key=str(b))
        parser = argparse.ArgumentParser()
        build_screen_parser(parser.add_subparsers(), lambda sub, help_text: sub.add_argument("--json", action="store_true"))
        args = parser.parse_args(["screen", "stop"])
        assert args.screen_func(args) == 1 and not stops
        args = parser.parse_args(["screen", "stop", "--force"])
        assert args.screen_func(args) == 0
        assert stops == [lease.AGENT]
        assert lease.get(profile_key=str(a)).holder == lease.AGENT
    finally:
        reset_hermes_home_override(token)


def test_stop_resolves_provider_before_judging_unbound_profile_lease(monkeypatch, tmp_path, clean_lease):
    """Fails if stop reads A's private lease before binding it to B's shared screen."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from bots.desktop import runtime
    from tui_gateway import server

    a, b = tmp_path / "profile-a", tmp_path / "profile-b"
    a.mkdir()
    b.mkdir()
    lease.bind_screen("fake", "vm:shared", profile_key=str(b))
    lease.acquire("viewer-b", profile_key=str(b))
    calls = []

    def bind_a_first():
        lease.bind_screen("fake", "vm:shared")
        calls.append("provider-resolved")
        return object(), str(a)

    monkeypatch.setattr(runtime, "screen_provider", bind_a_first)
    monkeypatch.setattr(runtime, "stop", lambda: calls.append("stop") or True)
    token = set_hermes_home_override(a)
    try:
        response = server.handle_request({"jsonrpc": "2.0", "id": 3, "method": "display.stop", "params": {}})
    finally:
        reset_hermes_home_override(token)

    assert "error" in response
    assert calls == ["provider-resolved"]
    assert lease.get(profile_key=str(a)).holder == lease.HUMAN


def test_profile_delete_does_not_stop_or_release_shared_takeover(monkeypatch, tmp_path, clean_lease):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from bots.desktop import runtime
    from hermes_cli import profiles

    a, b = _bind_pair(tmp_path)
    lease.acquire("viewer-b", profile_key=str(b))
    stopped = []
    monkeypatch.setattr(runtime, "stop", lambda: stopped.append(True) or True)
    token = set_hermes_home_override(a)
    try:
        profiles._stop_bot_desktop(a)
    finally:
        reset_hermes_home_override(token)

    assert not stopped
    assert lease.get(profile_key=str(b)).holder == lease.HUMAN


def test_profile_delete_never_stops_a_provider_screen_it_was_not_bound_to(monkeypatch, tmp_path, clean_lease):
    """A provider may claim a profile whose screen was never opened. Deleting that profile must not reach
    provider.stop(): the machine behind it can be shared."""
    from bots.desktop import runtime
    from hermes_cli import profiles

    a = tmp_path / "never-opened"
    a.mkdir()
    stopped = []

    class Provider:
        name = display_name = "fake"

        def stop(self):
            stopped.append(True)
            return True

    monkeypatch.setattr(runtime, "screen_provider", lambda: (Provider(), str(a)))
    monkeypatch.setattr(runtime, "is_supported_host", lambda: True)
    profiles._stop_bot_desktop(a)
    assert stopped == []


def test_release_rpc_reports_an_unreadable_binding(clean_lease):
    from tui_gateway import server

    path = lease._binding_path(None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{torn", encoding="utf-8")
    try:
        response = server.handle_request(
            {"jsonrpc": "2.0", "id": 9, "method": "display.lease.release", "params": {"force": True}})
    finally:
        path.unlink()
    assert "screen binding is unknown" in response["error"]["message"]


@pytest.mark.asyncio
async def test_an_eviction_in_this_process_closes_the_viewer_without_waiting_for_the_poll(monkeypatch):
    from hermes_cli.web_routers import display

    monkeypatch.setattr(display, "_EVICTION_POLL_S", 3600.0)
    closed = []

    class Socket:
        async def close(self, *, code, reason):
            closed.append(code)

    evicted, polled = asyncio.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()
    watcher = asyncio.create_task(display._watch_eviction(
        Socket(), evicted, lambda: loop.call_soon_threadsafe(polled.set)))
    await polled.wait()  # the first disk read is done, so only the event can end the wait now
    evicted.set()
    await asyncio.wait_for(watcher, timeout=10)
    assert closed == [4000]


def test_unserved_profile_keeps_hint_with_provider_registered(monkeypatch):
    from bots.desktop import runtime, screen_registry
    from agent.prompt_builder import _bot_screen_hint

    monkeypatch.setattr(screen_registry, "list_providers", lambda: [object()])
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":88"})
    monkeypatch.setattr(lease, "binding", lambda profile_key=None: None)

    assert "own headless desktop is RUNNING on display :88" in _bot_screen_hint()


def test_watcher_note_obeys_each_profile_binding_not_process_provider_registry(monkeypatch, tmp_path):
    """Fails if watcher or prompt suppression leaks from a bound profile to its unserved neighbor."""
    from hermes_constants import hermes_home_key
    from bots.desktop import runtime, screen_registry
    from tui_gateway import server

    home_a, home_b = tmp_path / "unserved", tmp_path / "bound"
    home_a.mkdir()
    home_b.mkdir()
    key_a, key_b = hermes_home_key(home_a), hermes_home_key(home_b)
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    lease.bind_screen("fake", "fake:bound", profile_key=key_b)
    monkeypatch.setattr(screen_registry, "list_providers", lambda: [object()])
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":88"})

    class Agent:
        _gateway_turn_context_notes = ""

    agent_a, agent_b = Agent(), Agent()
    monkeypatch.setitem(server._sessions, "unserved-session", {"agent": agent_a, "profile_home": key_a})
    monkeypatch.setitem(server._sessions, "bound-session", {"agent": agent_b, "profile_home": key_b})
    payload = {"running": True, "display": ":88", "lease": {"holder": lease.AGENT}}

    server._notify_agents_of_screen_change(key_a, payload)
    server._notify_agents_of_screen_change(key_b, payload)

    assert "own headless desktop is RUNNING on display :88" in agent_a._gateway_turn_context_notes
    assert agent_b._gateway_turn_context_notes == ""

    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from agent.prompt_builder import _bot_screen_hint
    token_a = set_hermes_home_override(home_a)
    try:
        assert "own headless desktop is RUNNING on display :88" in _bot_screen_hint()
    finally:
        reset_hermes_home_override(token_a)
    token_b = set_hermes_home_override(home_b)
    try:
        assert _bot_screen_hint() == ""
    finally:
        reset_hermes_home_override(token_b)


def test_two_consecutive_same_epoch_record_moves_each_emit_one_event(monkeypatch, tmp_path):
    """Fails if the watcher tracks epoch alone or duplicates either observed move."""
    from hermes_constants import hermes_home_key
    from tui_gateway import server

    home = tmp_path / "watched-profile"
    home.mkdir()
    key = hermes_home_key(home)
    path = ["record-x"]
    events = []
    monkeypatch.setattr(server, "_hermes_home", str(home))
    monkeypatch.setattr(server, "_served_profile_homes", [])
    monkeypatch.setattr(server, "_broadcast_global_event", lambda event, payload=None: events.append((event, payload)))
    monkeypatch.setattr(lease, "lease_path", lambda profile_key=None: path[0])
    monkeypatch.setattr(lease, "get", lambda profile_key=None: lease.Lease(epoch=17))
    server._lease_epochs.pop(key, None)

    server._poll_lease_files()  # first sighting is silent
    for record in ("record-y", "record-z"):
        path[0] = record
        server._poll_lease_files()

    assert [event for event, _ in events] == ["display.lease", "display.lease"]
    assert [payload["profile_key"] for _, payload in events] == [key, key]


def test_path_change_with_same_epoch_is_a_distinct_lease_transition(monkeypatch):
    profile = "profile-a"
    monkeypatch.setitem(watch._lease_epochs, profile, ("record-one", 4))

    assert watch._claim_lease_epoch(profile, "record-two", 4) is True
    assert watch._claim_lease_epoch(profile, "record-two", 4) is False


def test_first_watcher_sighting_is_silent_but_local_transition_is_not(monkeypatch):
    profile = "profile-b"
    monkeypatch.delitem(watch._lease_epochs, profile, raising=False)

    assert watch._claim_lease_epoch(profile, "record", 0) is False
    assert watch._claim_lease_epoch(profile, "record", 1, local_change=True) is True
    assert watch._claim_lease_epoch(profile, "record", 1) is False
