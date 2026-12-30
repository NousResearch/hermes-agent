"""Error text the TUI gateway sends or logs carries no credential.

Provider and connection errors quote the request back (URL query, header, key). The clients show that
text as it is, so it is masked before it leaves, whatever ``security.redact_secrets`` says.
"""

import sys
import threading
import types

import pytest

from agent import redact
from tui_gateway import billing_view, mcp_rpc_helpers, server
from tui_gateway.user_messages import resume_failed_message

BODY = "Q7wE9rT2" * 5
FORMS = {
    "vendor key": f"401 for key sk-proj-{BODY}",
    "assignment": f"provider failed: access_token={BODY}",
    "url query": f"401 for url 'https://api.test/v1/models?key={BODY}'",
    "url userinfo": f"cannot reach https://user:{BODY}@api.test/v1",
    "bearer": f"rejected header Authorization: Bearer {BODY}",
}
LEAK = FORMS["vendor key"]


class _Client:
    def __init__(self):
        self.frames = []

    def write(self, frame):
        self.frames.append(frame)
        return True


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(redact, "_REDACT_ENABLED", False)  # the user's opt-out does not cover the wire
    return _Client()


@pytest.fixture
def session(client, monkeypatch):
    record = {"session_key": "key", "agent": None, "agent_ready": threading.Event(), "transport": client,
              "history_lock": threading.Lock(), "history": [], "cols": 80}
    monkeypatch.setitem(server._sessions, "sid", record)
    monkeypatch.setattr(server, "_get_usage", lambda _agent: {})
    return record


@pytest.mark.parametrize("text", FORMS.values(), ids=FORMS.keys())
def test_rpc_error_hides_the_credential(client, monkeypatch, text):
    def fail(*_a, **_k):
        raise RuntimeError(text)

    monkeypatch.setattr(server.subprocess, "run", fail)
    reply = server.handle_request({"id": "1", "method": "cli.exec", "params": {"argv": ["version"]}})

    assert reply["error"]["code"] == 5017
    assert BODY not in reply["error"]["message"]
    assert reply["error"]["message"].startswith(text.split()[0])  # the reason is still readable


def test_rpc_error_is_withheld_when_masking_fails(client, monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError("no patterns")

    monkeypatch.setattr(redact, "redact_sensitive_text", broken)
    assert server._err("1", 5000, LEAK)["error"]["message"] == redact.REDACTION_UNAVAILABLE


def test_ordinary_error_text_is_unchanged(client):
    text = "session busy: call +14155550123, then run /undo 2 (see https://docs.test/a?page=2)"
    assert server._err("1", 4009, text)["error"]["message"] == text


def test_failed_agent_build_hides_the_credential(client, session, monkeypatch):
    def fail(*_a, **_k):
        raise RuntimeError(LEAK)

    monkeypatch.setattr(server, "_make_agent", fail)
    monkeypatch.setattr(server, "_deferred_build_agent_kwargs", lambda *a, **k: {})
    monkeypatch.setattr(server, "_await_resume_history", lambda *a, **k: True)
    monkeypatch.setattr(server, "_set_session_context", lambda *a, **k: None)
    monkeypatch.setattr(server, "_clear_session_context", lambda *a, **k: None)
    monkeypatch.setattr(server, "_session_cwd", lambda *a, **k: None)
    monkeypatch.setattr(server, "_bind_build_profile_scopes", lambda *a, **k: None)
    monkeypatch.setattr(server, "_finish_agent_build", lambda *a, **k: None)
    server._start_agent_build("sid", session)
    session["_agent_build_thread"].join(timeout=30)

    errors = [f["params"]["payload"] for f in client.frames if f["params"]["type"] == "error"]
    assert errors and BODY not in str(errors)
    assert "could not start the assistant" in errors[0]["message"]


def test_raised_turn_error_hides_the_credential_everywhere(client, session, monkeypatch, tmp_path, capsys):
    crash_log = tmp_path / "crash.log"
    receipts = []
    monkeypatch.setattr(server, "_CRASH_LOG", str(crash_log))
    turn = server._TurnRun(agent=None, one_turn_restore=None, terminal_callback=receipts.append, receipt_committed=False)
    try:
        raise RuntimeError(LEAK)
    except RuntimeError as exc:
        server._recover_turn_exception("sid", session, turn, exc)

    frame = client.frames[-1]["params"]
    assert (frame["type"], frame["payload"]["status"]) == ("message.complete", "error")
    shown = {"frame": str(client.frames), "resume": str(session["inflight_turn"]), "receipt": str(receipts),
             "stderr": capsys.readouterr().err, "crash log": crash_log.read_text(encoding="utf-8")}
    assert all("401 for key" in text for text in shown.values()), shown
    assert [where for where, text in shown.items() if BODY in text] == []


@pytest.mark.parametrize("final_response, error", [
    ("", LEAK), (LEAK, LEAK), ("", "401 for key " + "x " * 188 + f"sk-proj-{BODY}"),  # cut inside the key when shown
], ids=["no reply", "error as reply", "long error"])
def test_returned_turn_error_hides_the_credential(client, session, final_response, error):
    receipts = []
    turn = server._TurnRun(agent=None, one_turn_restore=None, terminal_callback=receipts.append, receipt_committed=False)
    turn.result = {"final_response": final_response, "error": error, "failed": True}

    payload, _raw, status = server._complete_turn_payload(session, turn, None, 80)

    assert status == "error" and "401 for key" in payload["text"] and "401 for key" in payload["error"]
    assert BODY[:3] not in payload["text"]
    assert BODY not in str((payload, receipts, session["inflight_turn"]))


def test_a_partly_answered_turn_keeps_the_text_of_the_model(client, session):
    turn = server._TurnRun(agent=None, one_turn_restore=None, terminal_callback=None, receipt_committed=False)
    turn.result = {"final_response": "see https://docs.test/a?key=intro", "error": LEAK, "partial": True}

    payload, _raw, status = server._complete_turn_payload(session, turn, None, 80)

    assert (status, payload["text"]) == ("error", "see https://docs.test/a?key=intro")
    assert BODY not in payload["error"]


def test_failed_side_agent_hides_the_credential(client, session):
    done = threading.Event()

    def fail():
        raise RuntimeError(LEAK)

    server._spawn_side_agent("1", session, "t1", "sid", "background.complete", fail, cleanup=done.set)
    assert done.wait(30)
    text = client.frames[-1]["params"]["payload"]["text"]
    assert text.startswith("error: 401 for key") and BODY not in text


@pytest.mark.parametrize("result, shown", [
    ({"failed": True, "final_response": FORMS["url query"]}, False),
    ({"failed": True, "partial": True, "final_response": FORMS["url query"]}, True),
    ({"final_response": FORMS["url query"]}, True),
], ids=["failed", "partial", "answered"])
def test_only_a_failed_side_agent_reply_is_masked(client, monkeypatch, result, shown):
    from agent import background_review, side_question

    fork = types.SimpleNamespace(run_conversation=lambda **_k: result)
    monkeypatch.setattr(background_review, "build_cache_parity_fork", lambda *_a, **_k: (fork, {}, False))
    monkeypatch.setattr(background_review, "release_cache_parity_fork", lambda *_a, **_k: None)
    texts = {"background": server._final_response_text(result), "btw": side_question._answer_via_fork(None, "why?", [])}

    assert all(text.startswith("401 for url") for text in texts.values()), texts
    assert [BODY in text for text in texts.values()] == [shown, shown]


@pytest.mark.parametrize("error", [ValueError, RuntimeError])  # start_review reports a refused start as ValueError
def test_failed_review_start_hides_the_credential(client, session, monkeypatch, error):
    def fail(*_a, **_k):
        raise error(LEAK)

    session["agent"] = types.SimpleNamespace(_session_messages=[])
    monkeypatch.setattr("agent.review_engine.start_review", fail)
    text = server._format_live_review_output("sid", session, "")
    assert "401 for key" in text and BODY not in text


def test_failed_commands_and_model_switch_hide_the_credential(client, session, monkeypatch):
    def fail(*_a, **_k):
        raise RuntimeError(LEAK)

    session["agent"] = types.SimpleNamespace(_spawn_background_review=fail, valid_tool_names=set(), _session_messages=[],
                                             _notification_config=None, model="m", session_id="key")
    session["history"] = [{"role": "user", "content": "hi"}]
    session["pending_model_switch"] = {"raw": "m2"}
    session["agent_ready"].set()
    monkeypatch.setattr(server, "_dispatch_plugin_in_profile_scope", fail)
    monkeypatch.setattr(server, "_apply_model_switch", fail)
    monkeypatch.setattr(server, "_session_info", lambda *_a, **_k: {"model": "m"})
    server._apply_pending_model_switch("sid", session)
    slash = {"id": "1", "method": "slash.exec", "params": {"session_id": "sid", "command": "zzplugin x"}}
    shown = {
        "model switch": next(f["params"]["payload"]["text"] for f in client.frames
                             if f["params"]["type"] == "notification.show"),
        "plugin command": server.handle_request(slash)["result"]["output"],
        "refine": server._format_live_refine_output("sid", session, ""),
    }
    assert all("401 for key" in text for text in shown.values()), shown
    assert [name for name, text in shown.items() if BODY in text] == []


def test_compute_host_turn_error_hides_the_credential(client, session):
    server._on_compute_host_turn_done("1", "sid", session, {"type": "turn.error", "message": LEAK})

    sent = [f["params"]["payload"] for f in client.frames if f["params"]["type"] == "message.complete"]
    assert sent and "401 for key" in sent[0]["text"] and BODY not in str(client.frames)


def test_results_that_carry_an_error_hide_the_credential(client, monkeypatch):
    from hermes_cli import mcp_config

    def fail(*_a, **_k):
        raise RuntimeError(LEAK)

    monkeypatch.setattr(mcp_config, "probe_or_live_mcp_server", fail)
    results = {
        "billing call": server._billing_call("1", fail)["result"]["message"],
        "billing error": billing_view._serialize_billing_error(RuntimeError(LEAK))["message"],
        "mcp test": mcp_rpc_helpers.test_mcp_server_rpc("srv", {})["error"],
        "resume": resume_failed_message(RuntimeError(LEAK)),
    }
    assert all("401 for key" in text for text in results.values()), results
    assert [name for name, text in results.items() if BODY in text] == []


def test_thread_crash_hides_the_credential(client, monkeypatch, tmp_path, capsys):
    crash_log = tmp_path / "crash.log"
    monkeypatch.setattr(server, "_CRASH_LOG", str(crash_log))
    try:
        raise RuntimeError(LEAK)
    except RuntimeError:
        server._record_crash("thread exception", *sys.exc_info(), thread_name="t")

    logged, summary = crash_log.read_text(encoding="utf-8"), capsys.readouterr().err
    assert "Traceback" in logged and "[gateway-crash] thread t raised RuntimeError: 401 for key" in summary
    assert BODY not in logged + summary
