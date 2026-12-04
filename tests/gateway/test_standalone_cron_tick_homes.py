"""A deprecated standalone named gateway ticks only its own profile's cron store.

``profiles_to_serve`` keeps a ``gateway.standalone: true`` profile out of the host multiplexer and the
host record says a standalone gateway serves exactly its own profile. Its cron ticker, though, built
its tick set from ``profiles_to_serve(multiplex=True)``: default plus every other named profile,
gated only by a liveness probe that passes whenever the host gateway is down or not yet published.
Each of those profiles is then "not the launch profile" and delivers through a ``SharedRouteAdapters``
view of the STANDALONE process's adapters, whose Relay socket (another connector identity) now lends
to credentialless profiles: their jobs would run in the wrong process and leave through the wrong
instance. Real profile directories and config files; nothing is mocked but HOME.
"""
from types import SimpleNamespace

import hermes_yaml as yaml
import pytest

from gateway.config import GatewayConfig


@pytest.fixture
def hermes_root(tmp_path, monkeypatch):
    home = tmp_path / "home"
    root = home / ".hermes"
    for name, cfg in (("bob", {"gateway": {"standalone": True}}), ("alice", {})):
        profile = root / "profiles" / name
        profile.mkdir(parents=True)
        (profile / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (root / "config.yaml").write_text(yaml.safe_dump({"gateway": {"multiplex_profiles": True}}), encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: home)
    return root


def _tick_homes(monkeypatch, launch_home, *, multiplex):
    from gateway.run import _cron_tick_profile_homes

    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    return [name for name, _home in _cron_tick_profile_homes(GatewayConfig(multiplex_profiles=multiplex))]


def test_standalone_gateway_ticks_only_its_own_profile(hermes_root, monkeypatch):
    assert _tick_homes(monkeypatch, hermes_root / "profiles" / "bob", multiplex=False) == ["bob"]


def test_host_gateway_still_ticks_every_served_profile_and_never_the_standalone(hermes_root, monkeypatch):
    """Preservation: the host ticks default and every non-standalone profile, so nothing runs twice."""
    assert sorted(_tick_homes(monkeypatch, hermes_root, multiplex=True)) == ["alice", "default"]


def test_a_named_host_launch_still_ticks_the_roster(hermes_root, monkeypatch):
    """Preservation: a named profile launching the multiplexer (custom host root) is not standalone."""
    assert sorted(_tick_homes(monkeypatch, hermes_root / "profiles" / "alice", multiplex=True)) \
        == ["alice", "default"]


def test_standalone_relay_never_reaches_another_profiles_cron(hermes_root, monkeypatch):
    """The composed consequence: no other profile is ever handed the standalone process's adapters."""
    from cron.scheduler_provider import profile_delivery_adapters
    from gateway.config import Platform

    standalone_relay = SimpleNamespace(fronts_platform=lambda platform: True)
    homes = _tick_homes(monkeypatch, hermes_root / "profiles" / "bob", multiplex=False)
    lent = {name: profile_delivery_adapters(name, adapters={Platform.RELAY: standalone_relay},
                                            default_profile="bob", profile_adapters={}, profile_bot_platforms={})
            for name in homes if name != "bob"}
    assert not any(lent.values()), lent
