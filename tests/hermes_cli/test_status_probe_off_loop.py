"""/api/status does its local file reads off the event loop (#143561).

The handler runs on the loop that also serves the session WebSocket (Desktop), so a blocking read
of config.yaml / auth.json there stalls every other request for as long as the disk takes.
"""

import asyncio
import threading

import pytest


class _Stop(Exception):
    pass


@pytest.mark.asyncio
async def test_status_config_stamp_read_runs_off_the_event_loop(monkeypatch):
    import hermes_cli.config as config_mod
    from hermes_cli.web_routers import status as status_router

    loop_thread = threading.get_ident()
    seen = []

    def _check_config_version(*_a, **_kw):
        seen.append(threading.get_ident())
        raise _Stop()

    monkeypatch.setattr(config_mod, "check_config_version", _check_config_version)
    with pytest.raises(_Stop):
        await asyncio.wait_for(status_router.get_status(), 10)
    assert seen, "the config stamp was never read"
    assert seen[0] != loop_thread, "check_config_version ran on the event loop thread"


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [False, True])
async def test_runtime_file_read_runs_off_loop_and_keeps_result(monkeypatch, tmp_path, scoped):
    from gateway.status import GatewayLiveness
    from hermes_cli.web_routers import status as status_router

    loop_thread = threading.get_ident()
    calls = []
    runtime = {"gateway_state": "running", "active_agents": 1}

    def read(*args, **kwargs):
        calls.append((threading.get_ident(), args, kwargs))
        return runtime

    monkeypatch.setattr(status_router, "read_runtime_status", read)
    monkeypatch.setattr(status_router, "resolve_gateway_liveness",
                        lambda **_kw: GatewayLiveness(running=False, pid=None, source="none"))
    monkeypatch.setattr(status_router, "_load_configured_gateway_platforms", lambda: {})
    profile_dir = tmp_path / "profile" if scoped else None

    result = await status_router._resolve_gateway_status(profile_dir, None)

    assert len(calls) == 1
    thread, args, kwargs = calls[0]
    assert thread != loop_thread
    assert args == ()
    assert kwargs == ({"path": profile_dir / "gateway_state.json"} if scoped else {})
    assert result["runtime"] == runtime


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [False, True])
async def test_runtime_file_read_runs_off_loop_and_propagates_errors(monkeypatch, tmp_path, scoped):
    from hermes_cli.web_routers import status as status_router

    class _ReadError(RuntimeError):
        pass

    loop_thread = threading.get_ident()
    calls = []

    def read(*args, **kwargs):
        calls.append((threading.get_ident(), args, kwargs))
        raise _ReadError("disk unavailable")

    monkeypatch.setattr(status_router, "read_runtime_status", read)
    profile_dir = tmp_path / "profile" if scoped else None

    with pytest.raises(_ReadError, match="disk unavailable"):
        await status_router._resolve_gateway_status(profile_dir, None)

    assert len(calls) == 1
    thread, args, kwargs = calls[0]
    assert thread != loop_thread
    assert args == ()
    assert kwargs == ({"path": profile_dir / "gateway_state.json"} if scoped else {})
