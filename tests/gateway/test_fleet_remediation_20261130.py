from copy import deepcopy
import json
import threading
import time

from gateway.runtime_footer import FooteredReply
from gateway.session_events import SessionEvents
from hermes_cli.plugins import PluginManager


def test_footer_reply_reaches_real_event_observer():
    reply = FooteredReply("Answer with a newline\n", "runtime footer")
    clone = deepcopy(reply)
    assert clone == reply and clone.runtime_footer == reply.runtime_footer
    stream = SessionEvents()
    received = []
    stream.observers.add(received.append)
    stream.publish("test-fleet", {"text": reply})
    assert json.loads(json.dumps(received[-1]))["params"]["payload"]["text"] == str(reply)


def test_slow_policy_hook_fails_closed_with_bounded_total_time(monkeypatch, caplog):
    import hermes_cli.plugins_dispatch as hooks
    monkeypatch.setattr(hooks, "_PRE_TOOL_CALLBACK_BUDGET_SECS", 0.15)
    gate = threading.Event()
    manager = PluginManager()

    def stalled(**_):
        gate.wait(3)

    start = time.monotonic()
    try:
        result = manager._run_hook_callbacks("pre_tool_call", [stalled, stalled], {"tool_name": "read_file"})
        assert result[0]["action"] == "block"
        assert time.monotonic() - start < 1
        assert "tool=read_file" in caplog.text and "elapsed_ms=" in caplog.text
    finally:
        gate.set()


def test_cron_outcomes_distinguish_tool_errors_from_prose():
    from cron.scheduler import _cron_runtime_outcome
    for code, expected in [(401, "failed_auth"), (429, "failed_rate_limit")]:
        assert _cron_runtime_outcome({"messages": [{"role": "tool", "content": json.dumps({"error": f"HTTP {code}"})}]}) == expected
        assert _cron_runtime_outcome(error=f"RuntimeError: HTTP {code}") == expected
    assert _cron_runtime_outcome({"messages": [{"role": "tool", "content": '{"error":"Cell timed out after 300s; the session kernel was killed"}'}]}) == "timeout"
    assert _cron_runtime_outcome({"messages": [{"role": "assistant", "content": "Try again after HTTP 429."}]}) == "verified_ok"


def test_publication_failure_discards_held_success_notification():
    from gateway.completion_notifications import CompletionNotifications, hold_until_published

    pushes = []
    for publication_ok in (False, True):
        gate = CompletionNotifications()
        stream = SessionEvents()
        with gate.scope():
            assert hold_until_published(lambda: pushes.append("ready"))
            assert pushes == []
            try:
                stream.publish("test-fleet", {"text": "answer" if publication_ok else threading.Lock()})
            except TypeError:
                gate.finish(published=False)
            else:
                gate.finish(published=True)
        assert pushes == (["ready"] if publication_ok else [])
