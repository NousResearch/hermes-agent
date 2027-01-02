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


def test_a_hosted_plugin_gets_the_same_error_and_the_same_json():
    """Under ``plugins.isolation: host`` the call runs in Hermes: the error crosses the wire with its
    reason, and a payload whose keys look like the wire's own tags arrives as the same dict."""
    from hermes_cli.plugin_host_wire import decode, encode, error_payload, raise_remote
    from hermes_cli.plugin_rpc import PluginClientRequestError

    for reason in ("unanswered", "failed"):
        with pytest.raises(PluginClientRequestError) as crossed:
            raise_remote(error_payload(PluginClientRequestError("why", reason=reason)))
        assert (crossed.value.reason, str(crossed.value)) == (reason, "why")
    for data in ({"__record__": "Note", "title": "review"}, {"nested": [{"__bytes__": "x"}]}, {"__dict__": 1}):
        assert decode(encode(data)) == data


class _Viewer:
    def __init__(self):
        self.frames = []
        self.closed = False

    def write(self, frame):
        self.frames.append(frame)
        return True


def _events(*viewers):
    from types import SimpleNamespace

    from tui_gateway.transport import FanoutTransport
    return SimpleNamespace(fanout=FanoutTransport(*viewers), publish=lambda *a, **k: None)


def test_one_call_runs_in_one_window_and_a_decline_passes_it_on(monkeypatch):
    """Two windows that would both act get the request one at a time: the first declines, only the
    second ever receives it, and the answer is that window's. With every window declining the asker
    hears so at once, not at its deadline."""
    import threading
    import time

    from gateway import session_plugin_rpc
    from gateway.session_server_requests import resolve
    from tui_gateway.server_requests import NOT_SHOWN_CODE

    def ask(viewers):
        events = _events(*viewers)
        monkeypatch.setattr(session_plugin_rpc, "_find_live", lambda sid: (sid, type("L", (), {"event_stream": events})))
        out = {}
        worker = threading.Thread(target=lambda: out.setdefault("result", session_plugin_rpc.ask_session_client(
            "s1", {"plugin": "p", "name": "n", "payload": None}, timeout=30)))
        worker.start()
        return worker, out

    def answer(viewer, reply):
        wait_until(lambda: viewer.frames, timeout=5)
        assert resolve({"id": viewer.frames[-1]["id"], **reply}, transport=viewer)

    bystander, owner, second = _Viewer(), _Viewer(), _Viewer()
    worker, out = ask([bystander, owner, second])
    answer(bystander, {"error": {"code": NOT_SHOWN_CODE, "message": "not here"}})
    answer(owner, {"result": {"ok": True, "value": 7}})
    worker.join(5)
    assert out["result"] == {"ok": True, "value": 7}
    assert [len(v.frames) for v in (bystander, owner, second)] == [1, 1, 0]

    # A viewer that drops AFTER receiving it may still be acting: the call ends, never passed on.
    terminal, gone, next_window = _Viewer(), _Viewer(), _Viewer()
    worker, out = ask([terminal, gone, next_window])
    started = time.monotonic()
    answer(terminal, {"error": {"code": -32601, "message": "a terminal"}})
    wait_until(lambda: gone.frames, timeout=5)
    gone.closed = True
    worker.join(5)
    assert out["result"] is None and time.monotonic() - started < 5
    assert next_window.frames == []

    # A window that took it and then moved to another agent may have acted too: unanswered, never passed on.
    moved, next_window = _Viewer(), _Viewer()
    worker, out = ask([moved, next_window])
    answer(moved, {"error": {"code": session_plugin_rpc.ABANDONED_CODE, "message": "moved to another agent"}})
    worker.join(5)
    assert out == {"result": None} and next_window.frames == []


def test_a_broadcast_settles_once_every_recipient_declined_or_left():
    """A window request written to every viewer: a viewer attaching after it went out never received
    it and is not waited for; a recipient that disconnects after the others declined ends it too."""
    import threading
    import time

    from gateway.session_server_requests import ask_viewer_result, resolve
    from tui_gateway.server_requests import NOT_SHOWN_CODE

    declines, leaves = _Viewer(), _Viewer()
    events = _events(declines, leaves)
    out = {}
    worker = threading.Thread(target=lambda: out.setdefault("result", ask_viewer_result(
        events, "s1", "preview.read", {}, timeout=30, replay=False)))
    started = time.monotonic()
    worker.start()
    wait_until(lambda: declines.frames and leaves.frames, timeout=5)
    events.fanout.attach(_Viewer())  # attached later: never received it
    assert resolve({"id": declines.frames[0]["id"], "error": {"code": NOT_SHOWN_CODE, "message": "no"}},
                   transport=declines)
    assert worker.is_alive()
    leaves.closed = True
    worker.join(5)
    assert out["result"] == (None, "undelivered") and time.monotonic() - started < 5


def test_a_replayed_prompt_survives_a_reload_of_its_only_window():
    """A sudo/secret/clarify prompt is replayed to a reconnecting viewer: its only window closing
    (a reload) must leave it open for the replay to answer, not cancel it."""
    import threading

    from gateway.session_server_requests import ask_viewer_result, open_requests, resolve

    reloading = _Viewer()
    events = _events(reloading)
    out = {}
    worker = threading.Thread(target=lambda: out.setdefault("result", ask_viewer_result(
        events, "s1", "sudo", {}, timeout=30, replay=True)))
    worker.start()
    wait_until(lambda: reloading.frames, timeout=5)
    reloading.closed = True
    worker.join(1.5)
    assert worker.is_alive()
    replayed = open_requests(events, "s1")
    assert [r["id"] for r in replayed] == [reloading.frames[0]["id"]]
    assert resolve({"id": replayed[0]["id"], "result": {"value": "pw"}}, transport=_Viewer())
    worker.join(5)
    assert out["result"] == ({"value": "pw"}, "answered")
