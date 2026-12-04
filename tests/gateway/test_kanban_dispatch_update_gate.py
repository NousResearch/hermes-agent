from gateway import kanban_watchers_common as c


def test_dispatch_blocked_while_update_in_progress(monkeypatch):
    monkeypatch.setattr("agent.estop.check_paused", lambda *a, **k: False)
    monkeypatch.setattr("hermes_cli.update_lock.update_in_progress", lambda *a, **k: True)
    assert c._kanban_dispatch_allowed() is False


def test_dispatch_allowed_when_idle(monkeypatch):
    monkeypatch.setattr("agent.estop.check_paused", lambda *a, **k: False)
    monkeypatch.setattr("hermes_cli.update_lock.update_in_progress", lambda *a, **k: False)
    assert c._kanban_dispatch_allowed() is True
