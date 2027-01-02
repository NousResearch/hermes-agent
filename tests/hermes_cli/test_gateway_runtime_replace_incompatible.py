"""An owner from an older Hermes on the SAME home is replaced by ensure, never reported forever.

Upgrade path (Windows Desktop report, TUI "retrying in 30s" forever): the pre-protocol gateway a user
left running answers ``identify`` without ``runtime_protocol``. Every client of this install ensures
through ``ensure_gateway_runtime`` (TUI bootstrap, Desktop's ``hermes gateway ensure``), so that is
where the old owner is stopped the way ``hermes gateway stop`` stops it and the current one started.
A gateway of another install (a home that resolves outside this install's root) stays refused.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import gateway_runtime as runtime
from hermes_cli import gateway_runtime_replace as replace
from hermes_cli.gateway_runtime import GatewayDiscovery, GatewayEndpoint


def _ready(home: Path) -> GatewayDiscovery:
    return GatewayDiscovery("ready", GatewayEndpoint(
        profile_id=str(home), instance_id="new", authority_epoch=1, runtime_protocol=1,
        api_origin="http://127.0.0.1:1", supervisor="none", capabilities=frozenset({"session-authority-v1"})))


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = (tmp_path / ".hermes").resolve()
    home.mkdir()
    monkeypatch.setattr(runtime, "_update_fenced", lambda homes: False)
    return home


def _script(monkeypatch, verdicts):
    seen = []

    def discover(h, timeout=2.0):
        seen.append(h)
        return verdicts.pop(0) if len(verdicts) > 1 else verdicts[0]

    monkeypatch.setattr(runtime, "discover_gateway_endpoint", discover)
    return seen


def test_ensure_replaces_an_incompatible_owner_of_this_home(home, monkeypatch):
    stopped = []
    _script(monkeypatch, [GatewayDiscovery("incompatible", reason_code="runtime_protocol"),
                          GatewayDiscovery("absent"), _ready(home)])
    monkeypatch.setattr(replace, "replace_incompatible_owner",
                        lambda h, *, deadline: stopped.append(h) or None)
    from hermes_cli import gateway_runtime_service as service, gateway_runtime_start as start
    monkeypatch.setattr(service, "discover_existing_gateway_service", lambda h, deadline: None)
    monkeypatch.setattr(start, "spawn_unmanaged_gateway",
                        lambda h, deadline, idle_exit=False: SimpleNamespace(poll=lambda: None, pid=1))
    monkeypatch.setattr(start, "stdio_log_size", lambda h: 0)

    result = runtime.ensure_gateway_runtime(home, timeout=5)

    assert result.state == "ready"
    assert stopped == [home]


@pytest.mark.parametrize("sessions_only", [True, False])
def test_rollback_never_replaces_an_owner_that_won_the_race_to_restart(home, monkeypatch, sessions_only):
    import dataclasses

    from hermes_cli.windows_package_update_gateways import _restart_exited

    stopped = []
    owner = GatewayDiscovery("incompatible", reason_code="runtime_protocol")
    if sessions_only:
        endpoint = _ready(home).endpoint
        assert endpoint is not None
        owner = GatewayDiscovery("ready", dataclasses.replace(endpoint, sessions_only=True))
        monkeypatch.setattr(runtime, "_owner_has_live_work", lambda h: False)
    _script(monkeypatch, [owner, _ready(home)])
    monkeypatch.setattr(replace, "replace_incompatible_owner",
                        lambda h, *, deadline: stopped.append(h) or None)
    assert _restart_exited(os.getpid(), 1.0, home) is sessions_only
    assert not stopped


def test_desktop_rollback_ensure_refuses_an_incompatible_replacement_without_stopping_it(home, monkeypatch):
    import argparse
    from hermes_cli.subcommands.gateway import build_gateway_parser

    parser = argparse.ArgumentParser()
    build_gateway_parser(parser.add_subparsers(), cmd_gateway=print, cmd_proxy=print, cmd_gateway_enroll=print)
    args = parser.parse_args(["gateway", "ensure", "--json", "--no-replace"])
    monkeypatch.setenv("HERMES_HOME", str(home))
    _script(monkeypatch, [GatewayDiscovery("incompatible", reason_code="runtime_protocol"), _ready(home)])
    monkeypatch.setattr(replace, "replace_incompatible_owner", lambda *a, **kw: pytest.fail("stopped new owner"))
    with pytest.raises(SystemExit) as exit_info:
        args.func(args)
    assert exit_info.value.code == 3


def test_a_current_protocol_owner_without_session_authority_is_not_replaced(home, monkeypatch):
    """Only the upgrade leftover (no/old ``runtime_protocol``) is replaced; a current owner that
    lacks a capability is a configuration verdict, reported as before."""
    calls = []
    _script(monkeypatch, [GatewayDiscovery("incompatible", reason_code="session_authority_unavailable")])
    monkeypatch.setattr(replace, "replace_incompatible_owner",
                        lambda h, *, deadline: calls.append(h) or None)
    result = runtime.ensure_gateway_runtime(home, timeout=5)
    assert result.reason_code == "session_authority_unavailable" and calls == []


def test_ensure_replaces_at_most_once_then_reports(home, monkeypatch):
    calls = []
    _script(monkeypatch, [GatewayDiscovery("incompatible", reason_code="runtime_protocol")])
    monkeypatch.setattr(replace, "replace_incompatible_owner",
                        lambda h, *, deadline: calls.append(h) or None)

    result = runtime.ensure_gateway_runtime(home, timeout=5)

    assert (result.state, result.reason_code) == ("incompatible", "runtime_protocol")
    assert calls == [home]


def test_a_refused_replacement_is_reported_with_its_reason(home, monkeypatch):
    _script(monkeypatch, [GatewayDiscovery("incompatible", reason_code="runtime_protocol")])
    monkeypatch.setattr(replace, "replace_incompatible_owner",
                        lambda h, *, deadline: "foreign_install")

    result = runtime.ensure_gateway_runtime(home, timeout=5)

    assert (result.state, result.reason_code) == ("incompatible", "runtime_protocol")
    assert result.detail and "another Hermes install" in result.detail


# --- the stop itself -------------------------------------------------------------------------------

def _owner_payload(home: Path, pid: int, start_time):
    # MAIN's identify: no runtime_protocol, kind/pid/start_time/hermes_home from its pid record.
    return {"protocol": 1, "kind": "hermes-gateway", "pid": pid, "start_time": start_time,
            "hermes_home": str(home), "supervisor": "manual"}


@pytest.fixture
def owner(home, monkeypatch):
    """A live process standing in for the old daemon; the replacement must SIGTERM exactly it."""
    import subprocess
    import sys
    from gateway.status import get_process_start_time
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    monkeypatch.setattr(replace, "_identify", lambda h, timeout: (home, _owner_payload(
        home, proc.pid, get_process_start_time(proc.pid))))
    yield proc
    if proc.poll() is None:
        proc.kill()
    proc.wait()


@pytest.mark.platforms("linux")
def test_replacement_stops_the_verified_old_owner_with_a_planned_stop(home, owner, monkeypatch):
    import time
    monkeypatch.setattr(replace, "_install_root", lambda: home)
    refusal = replace.replace_incompatible_owner(home, deadline=time.monotonic() + 15)
    assert refusal is None
    assert owner.wait(5) is not None


@pytest.mark.platforms("linux")
def test_replacement_refuses_a_recycled_pid(home, owner, monkeypatch):
    import time
    monkeypatch.setattr(replace, "_install_root", lambda: home)
    monkeypatch.setattr(replace, "_identify", lambda h, timeout: (home, _owner_payload(home, owner.pid, 1)))
    assert replace.replace_incompatible_owner(home, deadline=time.monotonic() + 5) == "owner_unverified"
    assert owner.poll() is None


@pytest.mark.platforms("linux")
def test_replacement_refuses_another_installs_owner(tmp_path, home, owner, monkeypatch):
    """A home that resolves outside this install's root (a profile symlinked into another install)
    is that install's: its gateway is never stopped from here."""
    import time
    other_root = (tmp_path / "other").resolve()
    other_root.mkdir()
    monkeypatch.setattr(replace, "_install_root", lambda: other_root)
    assert replace.replace_incompatible_owner(home, deadline=time.monotonic() + 5) == "foreign_install"
    assert owner.poll() is None


@pytest.mark.platforms("linux")
def test_replacement_refuses_an_owner_serving_another_home(tmp_path, home, owner, monkeypatch):
    import time
    from gateway.status import get_process_start_time
    elsewhere = (tmp_path / "elsewhere").resolve()
    monkeypatch.setattr(replace, "_install_root", lambda: home)
    monkeypatch.setattr(replace, "_identify", lambda h, timeout: (home, _owner_payload(
        elsewhere, owner.pid, get_process_start_time(owner.pid))))
    assert replace.replace_incompatible_owner(home, deadline=time.monotonic() + 5) == "foreign_install"
    assert owner.poll() is None


def test_replacement_never_targets_itself(home, monkeypatch):
    import time
    monkeypatch.setattr(replace, "_install_root", lambda: home)
    monkeypatch.setattr(replace, "_identify", lambda h, timeout: (home, _owner_payload(home, os.getpid(), 1)))
    assert replace.replace_incompatible_owner(home, deadline=time.monotonic() + 5) == "owner_unverified"


# --- a service-managed old owner (#143144, #143547 GW-31) --------------------------------------------

def test_the_units_own_deactivation_after_a_replacement_is_waited_out(home, monkeypatch):
    """Stopping a systemd-run old owner leaves its unit ``deactivating`` for a moment (ExecStopPost runs,
    then ``Restart=`` relaunches it). That window is this call's own stop, not a refusal: ensure waits
    it out instead of failing the client with ``Gateway draining: service_draining``."""
    from hermes_cli import gateway_runtime_service as service
    _script(monkeypatch, [GatewayDiscovery("incompatible", reason_code="runtime_protocol"),
                          GatewayDiscovery("absent"), GatewayDiscovery("absent"), GatewayDiscovery("absent"),
                          GatewayDiscovery("absent"), _ready(home)])
    monkeypatch.setattr(replace, "replace_incompatible_owner", lambda h, *, deadline: None)
    probes = []

    def discover_service(h, deadline):
        probes.append(h)
        if len(probes) == 1:
            raise service.RuntimeStartError("service_draining", "draining")
        return service.ExistingService("systemd", ("systemctl", "--user", "start", "hermes-gateway.service"), True)

    monkeypatch.setattr(service, "discover_existing_gateway_service", discover_service)

    result = runtime.ensure_gateway_runtime(home, timeout=5)

    assert result.state == "ready", (result.state, result.reason_code)
    assert len(probes) >= 2


def test_service_draining_without_a_replacement_is_still_reported(home, monkeypatch):
    """Only this call's own stop is waited out; a unit someone else is stopping stays a verdict."""
    from hermes_cli import gateway_runtime_service as service
    _script(monkeypatch, [GatewayDiscovery("absent")])

    def discover_service(h, deadline):
        raise service.RuntimeStartError("service_draining", "draining")

    monkeypatch.setattr(service, "discover_existing_gateway_service", discover_service)
    result = runtime.ensure_gateway_runtime(home, timeout=5)
    assert (result.state, result.reason_code) == ("draining", "service_draining")


def test_an_old_owner_relaunched_after_the_stop_names_the_remedy_that_refreshes_its_service(home, monkeypatch):
    """A unit still pinned to the old install brings the old gateway straight back after the stop.
    ``hermes gateway stop`` cannot fix that (the next ensure's ``systemctl start`` relaunches the same
    pin); ``hermes gateway restart`` rewrites the unit to this install first, so it is the remedy."""
    _script(monkeypatch, [GatewayDiscovery("incompatible", reason_code="runtime_protocol")])
    monkeypatch.setattr(replace, "replace_incompatible_owner", lambda h, *, deadline: None)

    result = runtime.ensure_gateway_runtime(home, timeout=5)

    assert (result.state, result.reason_code) == ("incompatible", "runtime_protocol")
    assert "hermes gateway restart" in result.detail
    assert "hermes gateway stop" not in result.detail
