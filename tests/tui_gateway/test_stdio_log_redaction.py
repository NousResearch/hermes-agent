"""``write_json`` keeps the system prompt out of a stdio that is a server log, not a client."""

import io
import json

from tui_gateway import server


def test_write_json_redacts_session_prompt_from_headless_fallback_only(monkeypatch):
    soul_marker = "SOUL_MARKER_MUST_NEVER_REACH_SERVER_LOGS_9d7f"
    system_prompt = soul_marker + "\n" + ("private prompt bytes " * 1_000)
    sid = "headless-log-sid"
    frame = server._event_frame(
        "session.info",
        sid,
        {
            "model": "test-model",
            "provider": "test-provider",
            "system_prompt": system_prompt,
        },
    )
    out = io.StringIO()
    monkeypatch.setenv("HERMES_SERVE_HEADLESS", "1")
    monkeypatch.setattr(server, "_real_stdout", out)
    monkeypatch.setattr(server, "current_transport", lambda: None)
    server._sessions.pop(sid, None)

    assert server.write_json(frame) is True

    log_text = out.getvalue()
    logged = json.loads(log_text)
    assert soul_marker not in log_text
    assert len(log_text.encode()) < 1_024
    assert logged["params"]["type"] == "session.info"
    assert logged["params"]["session_id"] == sid
    assert logged["params"]["payload"]["model"] == "test-model"
    assert logged["params"]["payload"]["provider"] == "test-provider"

    class _ClientTransport:
        def __init__(self):
            self.frames = []

        def write(self, obj):
            self.frames.append(obj)
            return True

    client = _ClientTransport()
    server._sessions[sid] = {"transport": client}
    try:
        assert server.write_json(frame) is True
        assert client.frames == [frame]
        assert client.frames[0]["params"]["payload"]["system_prompt"] == system_prompt
        assert soul_marker in json.dumps(client.frames[0])
    finally:
        server._sessions.pop(sid, None)


def test_write_json_redacts_session_prompt_on_dashboard_stdio_paths(monkeypatch):
    """`hermes dashboard` does not set HERMES_SERVE_HEADLESS, and its stdout is a log sink too. Cover both
    routes to that sink: a vanished session (fallback) and a session registered on ``_stdio_transport``."""
    soul_marker = "SOUL_MARKER_MUST_NEVER_REACH_DASHBOARD_LOGS_4b1e"
    sid = "dashboard-log-sid"
    frame = server._event_frame("session.info", sid, {"model": "m", "system_prompt": soul_marker})
    out = io.StringIO()
    monkeypatch.delenv("HERMES_SERVE_HEADLESS", raising=False)
    monkeypatch.setattr(server, "_stdio_is_rpc_channel", False)
    monkeypatch.setattr(server, "_real_stdout", out)
    monkeypatch.setattr(server, "current_transport", lambda: None)
    server._sessions.pop(sid, None)
    try:
        assert server.write_json(frame) is True
        server._sessions[sid] = {"transport": server._stdio_transport}
        assert server.write_json(frame) is True
    finally:
        server._sessions.pop(sid, None)

    log_text = out.getvalue()
    assert log_text.count('"session.info"') == 2
    assert soul_marker not in log_text
    assert frame["params"]["payload"]["system_prompt"] == soul_marker

    # The real `hermes --tui` stdio mode: stdout IS the client, so the prompt must still arrive.
    out = io.StringIO()
    monkeypatch.setattr(server, "_real_stdout", out)
    monkeypatch.setattr(server, "_stdio_is_rpc_channel", True)
    assert server.write_json(frame) is True
    assert soul_marker in out.getvalue()
