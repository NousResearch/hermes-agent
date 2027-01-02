"""The change watcher with nobody connected, and over many settled profiles.

With no client its broadcast-only watches rest, and nothing that moved meanwhile may be lost: the first pass after a
client connects reports it. While attended, a settled home's store path is not re-derived on every tick, and a home
that is re-pointed, replaced or newly served is still seen on the very next one."""

import os
from pathlib import Path

import pytest

import persistence_assembly
from tests.tui_gateway.test_change_watcher import _event_payloads, _write_session_change, watcher_home
from tui_gateway import server

__all__ = ["watcher_home"]  # the fixture, shared with the attended tests


@pytest.fixture()
def clients(monkeypatch):
    connected = set()
    monkeypatch.setattr(server, "_live_transports", connected)
    monkeypatch.setattr(server, "_stdio_is_rpc_channel", False)
    monkeypatch.setattr(server, "_broadcast_skin_if_changed", lambda: None)
    return connected


@pytest.fixture()
def tick(monkeypatch):
    """One pass of the watcher's loop, *seconds* after the last."""
    clock = [1000.0]
    monkeypatch.setattr(server.time, "monotonic", lambda: clock[0])

    def advance(seconds=5.0):
        clock[0] += seconds
        server._watch_pass()
    return advance


def test_what_moved_with_nobody_connected_is_reported_on_the_first_pass_after_a_client_connects(
        watcher_home, clients, tick, monkeypatch):
    home, events = watcher_home
    _write_session_change(home / "state.db", "before")
    tick()

    probed = []
    real = server._sessions_sig
    monkeypatch.setitem(server._CHANGE_WATCHES, "sessions.changed",
                        (0.5, lambda: probed.append(1) or real(), dict, server._sessions_changed_payload))
    for _ in range(5):
        tick()
    assert probed == []  # nobody to tell

    _write_session_change(home / "state.db", "while away")
    (home / "cron" / "jobs.json").write_text("[]")
    tick()
    assert events == []

    clients.add(object())
    tick(0.5)
    assert len(_event_payloads(events, "sessions.changed")) == 1
    assert len(_event_payloads(events, "cron.changed")) == 1


def test_watches_that_act_inside_this_process_keep_running_with_nobody_connected(watcher_home, clients, tick, monkeypatch):
    """A skill edited on disk retires this process's command catalogs whether or not a client is connected."""
    ran = []
    for event in ("skills.changed", "groups.changed"):
        interval, _sig, *rest = server._CHANGE_WATCHES[event]
        monkeypatch.setitem(server._CHANGE_WATCHES, event, (interval, lambda event=event: ran.append(event), *rest))
    tick()
    ran.clear()
    tick(60)
    assert sorted(ran) == ["groups.changed", "skills.changed"]


def test_the_stdio_tui_counts_as_a_connected_client(watcher_home, clients, tick, monkeypatch):
    home, events = watcher_home
    monkeypatch.setattr(server, "_stdio_is_rpc_channel", True)
    tick()
    (home / "cron" / "jobs.json").write_text("[]")
    tick()
    assert len(_event_payloads(events, "cron.changed")) == 1


def _paths(sig):
    return {name: entry.db_path for name, entry in sig.items()}


@pytest.fixture()
def served(watcher_home, monkeypatch):
    """Serve extra homes beside the launch home."""
    homes = set()
    monkeypatch.setattr(server, "_served_profile_homes", homes)

    def add(home: Path, *, make=True):
        if make:
            home.mkdir(parents=True)
        homes.add(home)
        return home
    return add


def test_settled_homes_are_not_resolved_again_each_tick(watcher_home, served, monkeypatch):
    home, _events = watcher_home
    built = []
    real = persistence_assembly.profile_scope
    monkeypatch.setattr(persistence_assembly, "profile_scope", lambda *a, **k: built.append(k.get("home")) or real(*a, **k))
    one = served(home / "profiles" / "one")
    first = _paths(server._sessions_sig())
    built.clear()
    assert _paths(server._sessions_sig()) == first and built == []

    # A newly served profile is there on the next read, and only it is resolved.
    two = served(home / "profiles" / "two")
    now = _paths(server._sessions_sig())
    assert set(now.values()) == {*first.values(), two / "state.db"} and one / "state.db" in now.values()
    assert built == [two]


def test_a_served_home_that_is_repointed_or_replaced_is_read_at_its_new_place(watcher_home, served, tmp_path):
    home, _events = watcher_home
    targets = [tmp_path / "disk-a" / "bot", tmp_path / "disk-b" / "bot"]
    for n, target in enumerate(targets):
        target.mkdir(parents=True)
        _write_session_change(target / "state.db", f"t{n}")
    link = home / "profiles" / "bot"
    link.parent.mkdir()
    try:
        link.symlink_to(targets[0], target_is_directory=True)
    except OSError:
        pytest.skip("no symlinks here")
    served(link, make=False)

    assert server._watched_store(link) == targets[0] / "state.db"
    before = server._sessions_sig()
    link.unlink()
    link.symlink_to(targets[1], target_is_directory=True)
    assert server._watched_store(link) == targets[1] / "state.db"
    assert server._sessions_sig() != before

    # The folder the link names moves away and a different one takes its name: same path, another store.
    before = server._sessions_sig()
    os.rename(targets[1], tmp_path / "disk-b" / "old")
    targets[1].mkdir()
    _write_session_change(targets[1] / "state.db", "replacement")
    assert server._watched_store(link) == targets[1] / "state.db"
    assert server._sessions_sig() != before

    # A real folder in place of the link.
    link.unlink()
    link.mkdir()
    assert server._watched_store(link) == link / "state.db"

    # And a link in place of the real folder.
    link.rmdir()
    link.symlink_to(targets[0], target_is_directory=True)
    assert server._watched_store(link) == targets[0] / "state.db"
