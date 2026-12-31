"""``set_theme`` picker bridge: the model can tell a pick, a dismissed card and an expired one apart.
See tui_gateway.theme_bridge.theme_request."""

import json
from types import SimpleNamespace

import pytest

from tui_gateway import server, server_requests, theme_bridge


@pytest.mark.parametrize(("answer", "elapsed", "result"), [
    ({"picked": {"accent": "violet"}}, 4.0, {"success": True, "picked": {"accent": "violet"}}),
    ({"said": " make it pink "}, 4.0, {"said": "make it pink"}),
    ({"cancelled": True}, 4.0, {"cancelled": True}),
    (None, 4.0, {"cancelled": True}),
    (None, theme_bridge.THEME_PICK_TIMEOUT_S, {"timed_out": True}),
])
def test_pick_outcomes(monkeypatch, answer, elapsed, result):
    clock = iter((0.0, elapsed))
    sent = []

    def fake_send(method, sid, params, *, timeout, **_kw):
        sent.append((method, sid, params, timeout))
        return answer

    monkeypatch.setattr(server_requests, "send", fake_send)
    monkeypatch.setattr(theme_bridge, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    monkeypatch.setitem(server._sessions, "s1", {})

    assert theme_bridge.theme_request("s1", {"picker": "accent"}) == result
    assert sent == [("theme.pick", "s1", {"picker": "accent"}, theme_bridge.THEME_PICK_TIMEOUT_S)]


@pytest.mark.parametrize(("answer", "expected"), [
    ('{"success": true, "applied": {"accent": "violet"}}', {"success": True, "applied": {"accent": "violet"}}),
    ('{"success": false, "error": "not shown"}', {"success": False, "error": "not shown"}),
    ("", {"success": False, "error": "No Hermes Desktop window answered the theme request."}),
    ("{bad", {"success": True, "text": "{bad"}),
    ("null", {"success": False, "error": "Hermes Desktop returned an invalid theme response."}),
])
def test_apply_answers_reach_the_tool(monkeypatch, answer, expected):
    """A renderer's JSON-RPC answer reaches the real session callback and tool."""
    from tools.set_theme_tool import set_theme_tool

    def respond(frame):
        assert frame["method"] == "theme.apply"
        assert frame["params"] == {"session_id": "s1", "accent": "violet"}
        assert server_requests.resolve_response({
            "jsonrpc": "2.0", "id": frame["id"], "result": {"value": answer},
        })

    monkeypatch.setattr(server_requests, "_write", respond)
    monkeypatch.setattr(server_requests, "_answerable", lambda sid: True)
    callback = server._agent_cbs("s1")["theme_callback"]

    assert json.loads(set_theme_tool(accent="violet", callback=callback)) == expected
    assert not server_requests.open_requests("s1")


def test_the_session_callbacks_reach_the_bridge(monkeypatch):
    """Built the way production builds them: server._agent_cbs, rebound to server.py's globals."""
    calls = []
    monkeypatch.setattr(theme_bridge, "theme_request", lambda sid, payload: calls.append((sid, payload)) or {"success": True})

    assert server._agent_cbs("s1")["theme_callback"]({"accent": "violet"}) == {"success": True}
    assert calls == [("s1", {"accent": "violet"})]
