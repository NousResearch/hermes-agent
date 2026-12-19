"""A secondary profile's reconnect attempt loads its gateway config in a worker thread (#148575).

``load_gateway_config()`` reads config.yaml, .env, every bundled plugin.yaml and PM's Node stamp
while holding ``YAML_ENV_LOCK``. Run on the event loop from the reconnect lane, a saturated disk held
the loop past the liveness watchdog and the gateway was exit-75'd. The load must leave the loop and
still see the secondary profile's scope, not the launch profile's.
"""
import threading

import pytest

from gateway.config import GatewayConfig, Platform
from tests.gateway.test_multiplex_adapter_registry import _secondary_recovery_runner


@pytest.mark.asyncio
async def test_reconnect_loads_the_profile_config_off_the_event_loop(tmp_path, monkeypatch):
    from hermes_constants import get_hermes_home

    profile_home = tmp_path / "profiles" / "reviewer"
    profile_home.mkdir(parents=True)
    (profile_home / "config.yaml").write_text("model:\n  default: fixture\n", encoding="utf-8")
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda name: tmp_path / "profiles" / name)
    loads = []

    def recording_load(**_):
        loads.append((threading.get_ident(), get_hermes_home()))
        return GatewayConfig(multiplex_profiles=True)  # platform absent: the attempt stands down

    monkeypatch.setattr("gateway.config.load_gateway_config", recording_load)
    runner = _secondary_recovery_runner()
    stood_down = []
    monkeypatch.setattr(runner, "_stand_down_unbuilt_secondary", lambda *args: stood_down.append(args))

    assert await runner._secondary_reconnect_attempt("reviewer", Platform.TELEGRAM) == (None, None)

    [(load_thread, load_home)] = loads
    assert load_thread != threading.get_ident(), "load_gateway_config ran on the event loop"
    assert load_home == profile_home
    assert stood_down == [("reviewer", Platform.TELEGRAM, "disabled in config")]
