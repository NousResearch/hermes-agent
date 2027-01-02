"""A dashboard whose dependencies are broken never takes the gateway's event loop down.

``hermes_cli.web_server`` raises ``SystemExit`` when fastapi cannot load. A ``SystemExit`` escaping
an asyncio task re-raises out of the loop, so the READY warm-up (or the first dashboard request)
stopped messaging along with the dashboard (#144290).
"""
import asyncio
import sys
import types

from gateway import run_api


def test_broken_dashboard_import_fails_the_dashboard_not_the_loop(monkeypatch):
    monkeypatch.delitem(sys.modules, "hermes_cli.web_server", raising=False)
    monkeypatch.setitem(sys.modules, "fastapi.middleware.cors", None)  # a dependency that will not load
    runner = types.SimpleNamespace()
    mount = run_api.GatewayDashboardMount(runner, types.SimpleNamespace(bound_host="127.0.0.1", bound_port=1))
    runner.session_api = types.SimpleNamespace(app=mount)
    sent = []

    async def gateway():
        run_api.warm_gateway_dashboard(runner)  # the READY hook
        await asyncio.wait({runner._gateway_dashboard_warmup})

        async def send(message):
            sent.append(message)
        await mount({"type": "http", "method": "GET", "path": "/api/status", "headers": []}, None, send)
        return "messaging still running"

    try:
        outcome = asyncio.run(gateway())
    except BaseException as exc:  # what main did: the loop itself raised
        outcome = f"loop died: {type(exc).__name__}"
    assert outcome == "messaging still running"
    assert sent[0]["status"] == 500
    assert b"dashboard_unavailable" in sent[1]["body"]
    assert not mount.loaded
