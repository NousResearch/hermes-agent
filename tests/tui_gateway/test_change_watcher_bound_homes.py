"""A gateway owner paces its per-profile watches by who is looking.

A served profile a client has a chat open on is reported on the next pass. One nobody is bound to is
probed on a slower beat: its changes arrive late, never lost, and at once after a client binds to it."""

import sys
import types

import pytest

from tests.tui_gateway.test_change_watcher import _event_payloads, _write_session_change, watcher_home
from tui_gateway import server

__all__ = ["watcher_home"]  # the fixture, shared with the other watcher tests


@pytest.fixture()
def gateway(watcher_home, monkeypatch):
    """A gateway owner serving the launch home plus ``open`` (a viewer attached) and ``idle`` (none)."""
    home, events = watcher_home
    homes = {name: home / "profiles" / name for name in ("open", "idle")}
    authorities = {}
    for name, root in homes.items():
        root.mkdir(parents=True)
        (root / "config.yaml").write_text("display: {}\n")
        _write_session_change(root / "state.db", "seed")
        viewers = {"window": object()} if name == "open" else {}
        authorities[name] = types.SimpleNamespace(
            profile_id=str(root), sessions={"s": types.SimpleNamespace(subscribers=viewers)}, retiring=False)
    run_api = types.ModuleType("gateway.run_api")
    run_api._ACTIVE_RUNNER = types.SimpleNamespace(
        session_authorities=types.SimpleNamespace(serving=lambda: list(authorities.values())))
    monkeypatch.setitem(sys.modules, "gateway.run_api", run_api)
    monkeypatch.setattr("gateway.session_approval_mode.poll_approval_modes", lambda runner: None)
    monkeypatch.setattr(server, "_served_profile_homes", set(homes.values()))
    monkeypatch.setattr(server, "_sessions", {})
    monkeypatch.setattr(server, "_live_transports", set())

    clock = [1000.0]
    monkeypatch.setattr(server.time, "monotonic", lambda: clock[0])

    def tick(seconds=0.5):
        clock[0] += seconds
        server._broadcast_watched_changes()

    def reported():
        payloads = _event_payloads(events, "sessions.changed")
        events.clear()
        return sorted(name for payload in payloads for name in payload["profiles"])

    return types.SimpleNamespace(
        homes=homes, authorities=authorities, tick=tick, reported=reported, clock=clock)


def test_an_unwatched_profile_is_reported_late_and_a_watched_one_at_once(gateway):
    gateway.tick()
    for root in gateway.homes.values():
        _write_session_change(root / "state.db", "moved")

    gateway.tick(3.0)
    assert gateway.reported() == ["open"]
    gateway.tick(10.0)
    assert gateway.reported() == ["idle"]

    # A client opens a chat on it: the next tick reads it, without waiting out the slow beat.
    gateway.tick(3.0)
    _write_session_change(gateway.homes["idle"] / "state.db", "moved again")
    gateway.tick()
    assert gateway.reported() == []
    gateway.authorities["idle"].sessions["s"].subscribers["window"] = object()
    gateway.tick()
    assert gateway.reported() == ["idle"]


def test_followed_skins_of_unwatched_profiles_are_checked_on_the_slow_beat(gateway, monkeypatch):
    class Tab:  # a host-scoped socket follows every served profile
        host_scoped = True
        skin_home = None

        def write(self, frame):
            return True

    monkeypatch.setattr(server, "_live_transports", {Tab()})
    checked = []

    def read(home, fn):
        if fn.__name__ != "_skin_sig":
            return {}  # the payload of a home first seen
        checked.append((home, gateway.clock[0]))
        return ("default", None)

    monkeypatch.setattr(server, "_under_home", read)

    for _ in range(25):  # 12 s of passes
        gateway.clock[0] += 0.5
        server._broadcast_skin_if_changed()

    def beats(name):
        times = [at for home, at in checked if home == str(gateway.homes[name])]
        return [at - times[0] for at in times]

    assert beats("open") == [step / 2 for step in range(25)]
    assert beats("idle") == [0.0, 10.0]
