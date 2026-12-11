"""A plugin's Python half asks its own desktop half (``ctx.request_client`` → ``plugin.request``)."""
from __future__ import annotations

import asyncio

import pytest

from tests.gateway.test_onboarding_on_the_authority import _desktop, _request
from tests.waiting import async_wait_until, wait_until


@pytest.mark.asyncio
async def test_request_client_returns_the_desktop_halfs_answer_and_raises_on_none(tmp_path, monkeypatch):
    from gateway import run_api
    from hermes_cli.plugin_rpc import PluginClientRequestError
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    desktop = await _desktop(tmp_path, monkeypatch, [])
    monkeypatch.setattr(run_api, "_ACTIVE_RUNNER", desktop.authority.runner)
    ctx = PluginContext(PluginManifest(name="pen-canvas"), PluginManager())
    loop = asyncio.get_running_loop()
    try:
        created = await _request(desktop, 1, "session.create", {"source": "gui", "request_id": "plugin-request"})
        stored = created["result"]["stored_session_id"]
        assert "result" in await _request(desktop, 2, "session.resume", {"session_id": stored})

        async def ask_and_answer(reply):
            asked = loop.run_in_executor(None, lambda: ctx.request_client(stored, "canvas.run", {"n": 1}, timeout=20))

            def frame():
                return next((f for f in desktop.transport.frames
                             if isinstance(f, dict) and f.get("method") == "plugin.request"
                             and f["id"] not in answered), None)
            await async_wait_until(frame, timeout=10)
            sent = frame()
            answered.add(sent["id"])
            # The sender's id rides the frame: the window routes on it, so a plugin reaches only its own half.
            assert sent["params"] == {"session_id": stored, "plugin": "pen-canvas", "name": "canvas.run",
                                      "payload": {"n": 1}}
            await desktop.connection.dispatch({"jsonrpc": "2.0", "id": sent["id"], "result": reply})
            return await asyncio.wait_for(asked, 10)

        answered: set = set()
        assert await ask_and_answer({"ok": True, "value": {"nodes": ["a"]}}) == {"nodes": ["a"]}
        with pytest.raises(PluginClientRequestError) as failed:
            await ask_and_answer({"ok": False, "error": "no handler for 'canvas.run'"})
        assert failed.value.reason == "failed" and "no handler" in str(failed.value)

        # No live session by that id in this process: refused at once, never a fallback value.
        with pytest.raises(PluginClientRequestError) as unanswered:
            await loop.run_in_executor(None, lambda: ctx.request_client("nobody", "canvas.run", timeout=20))
        assert unanswered.value.reason == "unanswered"
    finally:
        await desktop.connection.close()


def test_a_hosted_plugin_catches_the_same_error_with_its_reason():
    """Under ``plugins.isolation: host`` the call runs in Hermes and the error crosses the wire."""
    from hermes_cli.plugin_host_wire import error_payload, raise_remote
    from hermes_cli.plugin_rpc import PluginClientRequestError

    for reason in ("unanswered", "failed"):
        with pytest.raises(PluginClientRequestError) as crossed:
            raise_remote(error_payload(PluginClientRequestError("why", reason=reason)))
        assert (crossed.value.reason, str(crossed.value)) == (reason, "why")


def test_a_decline_leaves_the_request_to_the_viewer_that_acts():
    """A bystander window or a terminal declines; the window showing the chat still answers, and once
    every attached viewer declined the asker hears so at once, not at its deadline."""
    import threading
    import time
    from types import SimpleNamespace

    from gateway.session_server_requests import ask_viewer_result, resolve
    from tui_gateway.server_requests import NOT_SHOWN_CODE
    from tui_gateway.transport import FanoutTransport

    class _Viewer:
        def __init__(self):
            self.frames = []

        def write(self, frame):
            self.frames.append(frame)
            return True

    def ask(viewers):
        events = SimpleNamespace(fanout=FanoutTransport(*viewers), publish=lambda *a, **k: None)
        out = {}
        worker = threading.Thread(target=lambda: out.setdefault("result", ask_viewer_result(
            events, "s1", "plugin.request", {"plugin": "p", "name": "n", "payload": None}, timeout=30, replay=False)))
        worker.start()
        wait_until(lambda: all(v.frames for v in viewers), timeout=5)
        return viewers[0].frames[0]["id"], worker, out

    terminal, bystander, owner = _Viewer(), _Viewer(), _Viewer()
    rid, worker, out = ask([terminal, bystander, owner])
    assert resolve({"id": rid, "error": {"code": -32601, "message": "a terminal"}}, transport=terminal)
    assert resolve({"id": rid, "error": {"code": NOT_SHOWN_CODE, "message": "not here"}}, transport=bystander)
    assert worker.is_alive()
    assert resolve({"id": rid, "result": {"ok": True, "value": 7}}, transport=owner)
    worker.join(5)
    assert out["result"] == {"ok": True, "value": 7}

    alone, other = _Viewer(), _Viewer()
    rid, worker, out = ask([alone, other])
    started = time.monotonic()
    resolve({"id": rid, "error": {"code": NOT_SHOWN_CODE, "message": "not here"}}, transport=alone)
    resolve({"id": rid, "error": {"code": -32601, "message": "no handler"}}, transport=other)
    worker.join(5)
    assert out["result"] is None and time.monotonic() - started < 5
