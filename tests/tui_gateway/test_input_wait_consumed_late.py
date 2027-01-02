"""The TUI and CLI queues judge an input-wait notice when they start its turn, not when it was queued."""
import queue
import threading

import pytest

import terminal_backends.process_registry as pr
from agent.completion_notices.rendering import format_process_notification
from hermes_cli.cli_process_notifications import CLIProcessNotificationsMixin
from tui_gateway import server

ASKED = 'may be waiting for input at the prompt "Apply? [y/N]"'


class _Pty:
    """A PTY handle stand-in; the stdin command check keys its per-sink line by weak reference."""


@pytest.fixture
def asking(monkeypatch):
    registry = pr.ProcessRegistry()
    monkeypatch.setattr(pr, "process_registry", registry)
    monkeypatch.setattr(pr, "write_pty", lambda pty, raw: None)
    session = pr.ProcessSession(id="proc_ask", command="deploy", session_key="mine", notify_on_complete=True)
    session._pty = _Pty()
    registry._running[session.id] = session
    session.append_output("Apply? [y/N] ")
    session._last_output_at = 1.0
    registry._scan_input_waits(100.0)
    return registry


def _plain(sid="proc_watch"):
    return {"type": "watch_match", "session_id": sid, "session_key": "mine", "event_id": "evt-" + sid,
            "command": "serve", "pattern": "ERROR", "output": "RESULT_watch", "suppressed": 0}


@pytest.mark.parametrize("beside", [False, True])
@pytest.mark.parametrize("answered", ["before routing", "before its turn", None])
def test_the_tui_poller_drops_an_answered_notice(monkeypatch, asking, answered, beside):
    turns, shown = [], []
    monkeypatch.setattr(server, "_emit", lambda _kind, _sid, payload: shown.append(payload["text"]))
    monkeypatch.setattr(server, "_background_notifications_off", lambda session: False)
    monkeypatch.setattr(server, "_run_prompt_submit", lambda _r, _s, _ss, text, **_k: turns.append(str(text)) or True)
    session = {"history_lock": threading.RLock(), "session_key": "mine", "running": False}
    events = [asking.completion_queue.get_nowait()] + ([_plain()] if beside else [])
    if answered == "before routing":
        assert asking.submit_stdin("proc_ask", "y")["status"] == "ok"
    claim = server._notif_claim_turn

    def claim_turn(session):
        if answered == "before its turn":
            asking.submit_stdin("proc_ask", "y")
        return claim(session)
    monkeypatch.setattr(server, "_notif_claim_turn", claim_turn)

    server._notif_handle_ready("ui", session, events, set(), asking, format_process_notification, None, owned=True)

    ran = "\n".join(turns)
    assert ran.count(ASKED) == (0 if answered else 1)
    assert ran.count("RESULT_watch") == (1 if beside else 0)
    assert "\n".join(shown).count(ASKED) == (0 if answered == "before routing" else 1)
    assert session["running"] is bool(turns), "a dropped notice hands the turn back"
    assert asking.completion_queue.empty()


@pytest.mark.parametrize("beside", [False, True])
@pytest.mark.parametrize("answered", [True, False])
def test_the_cli_drops_a_notice_answered_while_it_waited_behind_other_input(asking, answered, beside):
    cli = type("Cli", (CLIProcessNotificationsMixin,), {})()
    vars(cli).update(session_id="mine", _pending_input=queue.Queue(), _background_notifications_suppressed=lambda: False)
    if beside:
        asking.completion_queue.put(_plain())
    cli._drain_process_notifications("cli-idle")
    pending = cli._pending_input.get_nowait()
    if answered:
        assert asking.submit_stdin("proc_ask", "y")["status"] == "ok"
    text, _voice, _seeded = cli._tui_unwrap_input(pending)
    assert (text or "").count(ASKED) == (0 if answered else 1)
    assert (text or "").count("RESULT_watch") == (1 if beside else 0)
    if text and not beside:
        assert text.display_kind == "internal_notification" and text.display_text == str(text)
