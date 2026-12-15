"""Session wakeups reach memory as Hermes turns, not as human input."""

import threading
from unittest.mock import Mock

from agent.turn_author import a2a_key
from tui_gateway import server


def test_kanban_batch_has_a_bot_memory_peer(monkeypatch):
    session = {"history_lock": threading.RLock(), "running": False}
    notices = ["first update", "second update"]
    submit = Mock(return_value=True)
    monkeypatch.setattr(server, "_collect_kanban_notifications", lambda session: notices)
    monkeypatch.setattr(server, "_emit", Mock())
    monkeypatch.setattr(server, "_run_prompt_submit", submit)

    server._notif_poll_kanban_scoped("sid", session)

    submit.assert_called_once()
    assert submit.call_args.args[3] == "first update\nsecond update"
    assert a2a_key(submit.call_args.kwargs.get("turn_author")) is not None
