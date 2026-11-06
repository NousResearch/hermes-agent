"""Background-process completions paint a compact title while the model keeps the raw wall."""
import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cli import HermesCLI
from agent.completion_notices.rendering import (
    PROCESS_COMPLETE_DISPLAY_KIND, format_process_notification, process_completion_display_text)
from tui_gateway import server

def _registry(events):
    return SimpleNamespace(
        drain_notifications=lambda **kw: [(e, format_process_notification(e)) for e in events],
        completion_queue=queue.Queue(), is_completion_consumed=lambda sid: False)

def _event(sid, exit_code, command="cd /tmp && bash long-build.sh"):
    return {"type": "completion", "session_id": sid, "session_key": "display-session", "command": command,
            "exit_code": exit_code, "completion_reason": "exited", "output": "web tsc=0\nSECRET_OUTPUT_LINE"}

@pytest.mark.parametrize("mode,expect_injected", [("off", False), ("concise", True), ("all", True)])
def test_drain_honors_background_process_notifications_off(monkeypatch, mode, expect_injected):
    """``off`` consumes completion events without injecting a REPL input (no spurious post-Ctrl+C
    turn, #123114); every other documented mode keeps injecting, and the durable claim/ack chain
    runs in all modes so an ``off`` session never leaves pending rows to replay on restart."""
    events = [_event("proc_off", 0)]
    cli = HermesCLI.__new__(HermesCLI)
    cli.session_id = "display-session"
    cli._pending_input = queue.Queue()
    monkeypatch.setattr("terminal_backends.process_registry.process_registry", _registry(events))
    acked = []
    monkeypatch.setattr("agent.subagents.background.claim_event_delivery", lambda *a: "claimed")
    monkeypatch.setattr("agent.subagents.background.complete_event_delivery", lambda *a: acked.append(a))
    monkeypatch.setattr("cli.CLI_CONFIG", {"display": {"background_process_notifications": mode}})
    cli._drain_process_notifications("cli-post-turn")
    assert acked, "events must still be claimed and acknowledged under every mode"
    assert cli._pending_input.empty() is (not expect_injected)
    if expect_injected:
        assert cli._pending_input.get_nowait() is not None


def test_off_mutes_process_wakes_but_subagent_results_still_land(monkeypatch):
    """``off`` is about background PROCESSES: a finished ``delegate_task(background=true)`` is a
    result the user asked for, never a notification to opt out of."""
    delegation = {"type": "async_delegation", "delegation_id": "d1", "session_key": "display-session",
                  "results": [{"status": "completed", "summary": "done", "goal": "audit"}]}
    events = [_event("proc_a", 0), {**_event("proc_b", 0), "type": "heartbeat", "seq": 1, "output": "line"}, delegation]
    cli = HermesCLI.__new__(HermesCLI)
    cli.session_id = "display-session"
    cli._pending_input = queue.Queue()
    monkeypatch.setattr("terminal_backends.process_registry.process_registry", _registry(events))
    monkeypatch.setattr("agent.subagents.background.claim_event_delivery", lambda *a: "claimed")
    monkeypatch.setattr("agent.subagents.background.complete_event_delivery", lambda *a: None)
    monkeypatch.setattr("cli.CLI_CONFIG", {"display": {"background_process_notifications": "off"}})
    cli._drain_process_notifications("cli-post-turn")
    queued = cli._pending_input.get_nowait()
    assert cli._pending_input.empty()
    assert queued.display_kind == "async_delegation_complete"


def test_heartbeat_wake_paints_one_line_and_persists_hidden(monkeypatch):
    """The model gets the output delta; the human gets a one-line receipt, and the persisted row is
    typed ``hidden`` so Desktop/TUI never paint the wake as a user bubble."""
    from agent.completion_notices.rendering import HEARTBEAT_DISPLAY_KIND, heartbeat_display_text
    beat = {**_event("proc_hb", None), "type": "heartbeat", "seq": 3, "elapsed": 422, "interval": 60,
            "output": "web tsc=0\nSECRET_OUTPUT_LINE"}
    cli = HermesCLI.__new__(HermesCLI)
    cli.session_id = "display-session"
    cli._pending_input = queue.Queue()
    monkeypatch.setattr("terminal_backends.process_registry.process_registry", _registry([beat]))
    monkeypatch.setattr("agent.subagents.background.claim_event_delivery", lambda *a: "claimed")
    monkeypatch.setattr("agent.subagents.background.complete_event_delivery", lambda *a: None)
    cli._drain_process_notifications("cli-idle")
    queued = cli._pending_input.get_nowait()
    assert queued == format_process_notification(beat)
    assert queued.display_kind == HEARTBEAT_DISPLAY_KIND == "hidden"
    assert queued.display_text == heartbeat_display_text(beat)
    assert "SECRET_OUTPUT_LINE" not in queued.display_text and "long-build.sh" in queued.display_text

def test_process_completion_display_keeps_payload_separate_across_surfaces(monkeypatch, capsys, tmp_path):
    events = [_event("proc_1", 0)]
    payload = format_process_notification(events[0])
    cli = HermesCLI.__new__(HermesCLI)
    cli.session_id = "display-session"
    cli._pending_input = queue.Queue()
    registry = _registry(events)
    monkeypatch.setattr("terminal_backends.process_registry.process_registry", registry)
    monkeypatch.setattr("agent.subagents.background.claim_event_delivery", lambda *a: "claimed")
    monkeypatch.setattr("agent.subagents.background.complete_event_delivery", lambda *a: None)
    cli._drain_process_notifications("cli-idle")
    for attr, value in {"_pending_resume_sessions": [], "_typed_voice_stop": lambda t: False,
                        "handle_bang_shell": lambda t: False, "_turn_summary_begin": lambda: None,
                        "_tui_after_turn": lambda: None, "_app": SimpleNamespace(invalidate=lambda: None),
                        "chat": Mock()}.items():
        setattr(cli, attr, value)
    cli._tui_process_one_input(cli._pending_input.get_nowait())
    visible = capsys.readouterr().out
    expected = process_completion_display_text(events)
    assert "long-build.sh" in expected and expected in visible
    assert "[IMPORTANT" not in visible and "SECRET_OUTPUT_LINE" not in visible
    queued = cli.chat.call_args.args[0]
    assert queued == payload  # the model still receives the full notification

    cli.conversation_history = []
    cli.agent = SimpleNamespace(run_conversation=Mock(return_value={}))
    cli._chat_stage_user_message(cli.agent, queued)
    staged = cli.conversation_history[-1]
    assert staged["content"] == payload and type(staged["content"]) is str
    assert staged["display_kind"] == PROCESS_COMPLETE_DISPLAY_KIND
    assert staged["display_metadata"]["display_text"] == expected

    from hermes_cli.cli_agent_setup_mixin import _collect_resume_entries
    entries, _, _ = _collect_resume_entries(cli.conversation_history, {}, lambda text: text)
    assert entries == [("event", expected)]

    # TUI gateway: the status line and the persisted turn carry the same compact title.
    emitted, submitted = [], []
    monkeypatch.setattr(server, "_emit", lambda *args: emitted.append(args))
    monkeypatch.setattr(server, "_notif_submit", lambda *args, **kw: submitted.append((args, kw)))
    monkeypatch.setattr(server, "_notif_claim_turn", lambda session: True)
    session = {"session_key": "display-session", "history_lock": threading.RLock()}
    server._notif_handle_ready("ui-session", session, events, set(), registry, format_process_notification, None,
                               owned=True)
    assert emitted[0][2] == {"kind": "process", "text": expected}
    (_rid, _sid, _session, text, _what), kwargs = submitted[0]
    assert text == payload
    assert kwargs["display_kind"] == PROCESS_COMPLETE_DISPLAY_KIND
    assert kwargs["display_metadata"] == {"display_text": expected}


def test_completion_notice_started_ago():
    """The completion notice carries the process's age so a lane can tell a result that
    surfaced long after spawn from a fresh one (sys-64zyx9)."""
    evt = {**_event("proc_age", 0), "started_at": time.time() - 205}
    assert (text := format_process_notification(evt)) and " Started 3m25s ago." in text


def test_completion_notice_superseded(monkeypatch):
    """A completion notice for a command the session already re-ran says SUPERSEDED by the
    newer proc id; the newer twin's own notice carries no supersession."""
    from terminal_backends.process_registry import ProcessRegistry, ProcessSession
    reg = ProcessRegistry()
    monkeypatch.setattr(reg, "_write_checkpoint", lambda **kw: None)
    older = ProcessSession(id="proc_old", command="bash repeat.sh", session_key="display-session",
                           started_at=1000.0, notify_on_complete=True)
    newer = ProcessSession(id="proc_new", command="bash repeat.sh", session_key="display-session",
                           started_at=2000.0, notify_on_complete=True)
    reg._running["proc_new"] = newer
    reg._publish_finished(older, True)
    evt = reg.completion_queue.get_nowait()
    assert evt["superseded_by"] == "proc_new"
    assert (text := format_process_notification(evt)) and "SUPERSEDED by proc_new." in text
    reg._running.pop("proc_new")
    reg._finished["proc_old"] = older
    reg._publish_finished(newer, True)
    assert "superseded_by" not in reg.completion_queue.get_nowait()
