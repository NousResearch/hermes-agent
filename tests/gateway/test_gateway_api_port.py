"""``gateway.api_port`` pins the port of main's private listener.

An OS sandbox that allows only known loopback ports cannot allow the ephemeral port the listener takes by
default, so the gateway can be told which one to use. The Webapp's own port (``webapp.port``) is unaffected.
"""
import json

import pytest

import gateway.run_runtime_listener as listener
from tests.gateway.fixtures.webapp_fallback_peer import free_port as _free_port, run as _run


def _with_gateway(monkeypatch, section):
    import hermes_cli.config

    monkeypatch.setattr(hermes_cli.config, "load_config_readonly", lambda: {"gateway": section})


@pytest.mark.parametrize("section", [{}, {"api_port": 0}, {"api_port": None}, {"api_port": "0"}, None])
def test_unset_or_zero_keeps_the_ephemeral_port(monkeypatch, section):
    _with_gateway(monkeypatch, section)
    assert listener.private_listener_port() == 0


@pytest.mark.parametrize("value", [8098, "8098"])  # text: what ${ENV} expansion yields
def test_a_port_number_is_used(monkeypatch, value):
    _with_gateway(monkeypatch, {"api_port": value})
    assert listener.private_listener_port() == 8098


@pytest.mark.parametrize("value", [65536, -1, "port", 80.5, True, False, 0.0])
def test_a_value_that_is_not_a_port_fails_with_the_key(monkeypatch, value):
    _with_gateway(monkeypatch, {"api_port": value})
    with pytest.raises(ValueError, match="gateway.api_port"):
        listener.private_listener_port()


def test_the_private_listener_listens_on_the_pinned_port(tmp_path):
    port = _free_port()
    report = _run(tmp_path, {"webapp": None, "api_port": port})
    assert report["start_error"] is None, report.get("start_traceback")
    assert report["api_origin"] == f"http://127.0.0.1:{port}"
    assert report["native_session_list"] is True


def test_a_bad_value_stops_the_listener_instead_of_taking_a_random_port(tmp_path):
    report = _run(tmp_path, {"webapp": None, "api_port": "port"})
    assert report["start_error"] is not None
    assert "gateway.api_port" in report["start_error"]
    assert report.get("api_origin") is None


def test_a_pinned_port_also_serves_native_clients_after_the_webapp_listener_fails(tmp_path):
    # The Webapp loses its listen race after its mount is up: the fallback private listener is pinned too.
    webapp_port, api_port = _free_port(), _free_port()
    report = _run(tmp_path, {"webapp": {"enabled": True, "port": webapp_port}, "fail_after_mount": True,
                             "api_port": api_port})
    assert report["start_error"] is None, report.get("start_traceback")
    assert report["status"]["state"] == "unavailable"
    assert report["api_origin"] == f"http://127.0.0.1:{api_port}"
    assert report["native_session_list"] is True


@pytest.mark.asyncio
async def test_a_bad_value_exits_ex_config_before_replace_touches_a_running_gateway(tmp_path, monkeypatch):
    """A config verdict: the generated units park on EX_CONFIG, and ``--replace`` must not stop a healthy
    gateway for a launch that cannot start."""
    from unittest.mock import AsyncMock

    from gateway.config import GatewayConfig
    from gateway.restart import GATEWAY_FATAL_CONFIG_EXIT_CODE
    from gateway.run import start_gateway

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(json.dumps({"gateway": {"api_port": "port"}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    touched = AssertionError("the running gateway was reached before the config verdict")
    monkeypatch.setattr("gateway.run._host_attach_or_none", AsyncMock(side_effect=touched))
    monkeypatch.setattr("gateway.status.get_running_pid", lambda: (_ for _ in ()).throw(touched))
    monkeypatch.setattr("tools.skills_sync.sync_skills", lambda quiet=True: None)
    monkeypatch.setattr("hermes_logging.setup_logging", lambda hermes_home, mode: tmp_path)
    monkeypatch.setattr("hermes_logging._add_rotating_handler", lambda *args, **kwargs: None)
    with pytest.raises(SystemExit) as exc:
        await start_gateway(config=GatewayConfig(), replace=True, verbosity=None)
    assert exc.value.code == GATEWAY_FATAL_CONFIG_EXIT_CODE


@pytest.mark.asyncio
async def test_a_value_turned_bad_after_the_check_still_exits_ex_config_at_the_listener(tmp_path, monkeypatch):
    """Edited to a non-port between the start's own check and the listener (``--replace`` waiting on the old
    gateway): still the config verdict, not status 1 that the service units retry."""
    import types

    from gateway import run_bootstrap
    from gateway.restart import GATEWAY_FATAL_CONFIG_EXIT_CODE

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(json.dumps({"gateway": {"api_port": "port"}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    runner = types.SimpleNamespace(session_authority=None, session_control_server=None,
                                   session_runtime_descriptor={})
    with pytest.raises(SystemExit) as exc:
        await run_bootstrap._start_gateway_listener_and_runner(runner, [False], idle_exit=True)
    assert exc.value.code == GATEWAY_FATAL_CONFIG_EXIT_CODE
