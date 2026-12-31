"""Lifecycle of the session-scoped slow build notice during prompt.submit."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock, local
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tui_gateway import server


@pytest.mark.parametrize(
    "outcome", ["ready", "cancel", "stopped", "timeout", "dead", "exception", "clear_error", "fast"]
)
def test_slow_build_notice_lasts_only_for_the_wait(monkeypatch, outcome):
    events = []

    def emit(event, sid, payload):
        events.append((event, sid, payload["key"]))
        if event == "notification.clear" and outcome == "clear_error":
            raise OSError("unable to clear notice")

    monkeypatch.setattr(server, "_emit", emit)
    monkeypatch.setattr(server, "_agent_build_wait_cap", lambda: 60)
    clock = Mock(side_effect=[0, 30, 60 if outcome == "timeout" else 35])
    monkeypatch.setattr(server, "time", SimpleNamespace(monotonic=clock))
    ready = Mock()
    session = {"agent_ready": ready, "running": True, "history_lock": Lock()}

    def wait(timeout):
        if ready.wait.call_count == 1:
            return outcome == "fast"
        if outcome in ("exception", "clear_error"):
            raise RuntimeError("wait interrupted")
        if outcome == "cancel":
            session["_turn_cancel_requested"] = True
        if outcome == "stopped":
            session["running"] = False
        if outcome == "dead":
            session["_agent_build_thread"] = SimpleNamespace(is_alive=lambda: False)
            ready.is_set.return_value = False
        return outcome == "ready"

    ready.wait.side_effect = wait
    if outcome in ("exception", "clear_error"):
        with pytest.raises(RuntimeError, match="wait interrupted"):
            server._wait_agent_for_prompt(session, "rid", "chat")
    else:
        result = server._wait_agent_for_prompt(session, "rid", "chat")
        if outcome in ("timeout", "dead"):
            assert result["error"]["code"] == 5032
        else:
            assert result is None

    assert events == ([] if outcome == "fast" else [
        ("notification.show", "chat", "agent-build-slow"),
        ("notification.clear", "chat", "agent-build-slow"),
    ])


@pytest.mark.parametrize("same_session", [True, False])
def test_old_wait_clears_only_its_own_notice(monkeypatch, same_session):
    clock = local()
    shown = {rid: Event() for rid in ("old", "new")}
    finish = {rid: Event() for rid in ("old", "new")}
    events = []

    def emit(event, sid, payload):
        events.append((clock.rid, event, sid))
        if event == "notification.show":
            shown[clock.rid].set()
        return True

    def wait(timeout):
        if clock.first:
            clock.first = False
            return False
        assert finish[clock.rid].wait(10)
        return True

    def session():
        return {"agent_ready": SimpleNamespace(wait=wait), "history_lock": Lock(),
                "running": True, "_turn_claim": object()}

    old = session()
    new = old if same_session else session()
    new_sid = "chat" if same_session else "other"
    monkeypatch.setattr(server, "_emit", emit)
    monkeypatch.setattr(server, "_agent_build_wait_cap", lambda: 60)
    monkeypatch.setattr(server, "time", SimpleNamespace(monotonic=lambda: next(clock.ticks)))

    def run(rid, sid, current):
        clock.rid, clock.first, clock.ticks = rid, True, iter([0, 30])
        return server._wait_agent_for_prompt(current, rid, sid)

    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            first = pool.submit(run, "old", "chat", old)
            assert shown["old"].wait(10)
            with new["history_lock"]:
                new["_turn_claim"] = object()
            second = pool.submit(run, "new", new_sid, new)
            assert shown["new"].wait(10)
            finish["old"].set()
            assert first.result(timeout=10) is None
            expected = [("old", "notification.show", "chat"), ("new", "notification.show", new_sid)]
            if not same_session:
                expected.append(("old", "notification.clear", "chat"))
            assert events == expected
            finish["new"].set()
            assert second.result(timeout=10) is None
            assert events == [*expected, ("new", "notification.clear", new_sid)]
        finally:
            for event in finish.values():
                event.set()
