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


@pytest.mark.parametrize("link, shown", [
    ("https://docs.test/a?page=2&topic=models#setup", True),
    ("https://docs.test/lookup?key=intro", False),  # a credential name decides, not whether the value looks secret
], ids=["ordinary field", "credential-named field"])
def test_only_a_credential_named_link_field_is_masked(client, link, shown):
    message = server._err("1", 4009, f"unknown model, see {link}")["error"]["message"]
    assert message.startswith("unknown model, see https://docs.test/")
    assert (link in message) is shown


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


def _codex_failure(error, stopped=False):
    """The Codex runtime's result for a turn that raised: ``partial``, no ``failed``, the error inside the reply."""
    from agent.codex_runtime import _turn_result
    return _turn_result((stopped, None), [], api_calls=0, completed=False, error=error,
                        final_response=f"Codex app-server turn failed: {error}. Use /model.")


def _codex_failure_during_stop(error):
    return _codex_failure(error, stopped=True)


def _cut_off(error):
    from agent.conversation_loop import _partial_turn_result
    return _partial_turn_result(error, [], 1)


@pytest.mark.parametrize("text", FORMS.values(), ids=FORMS.keys())
@pytest.mark.parametrize("build", [_codex_failure, _codex_failure_during_stop, _cut_off])
def test_an_error_inside_a_partial_reply_is_masked(client, session, monkeypatch, build, text):
    from agent import background_review, side_question

    result, receipts = build(text), []
    turn = server._TurnRun(agent=None, one_turn_restore=None, terminal_callback=receipts.append, receipt_committed=False)
    turn.result = result
    payload, _raw, status = server._complete_turn_payload(session, turn, None, 80)
    stopped = bool(result.get("interrupted"))  # a stopped turn is not kept for resume
    fork = types.SimpleNamespace(run_conversation=lambda **_k: result)
    monkeypatch.setattr(background_review, "build_cache_parity_fork", lambda *_a, **_k: (fork, {}, False))
    monkeypatch.setattr(background_review, "release_cache_parity_fork", lambda *_a, **_k: None)

    shown = {"frame": str(payload), "receipt": str(receipts), "resume": str(session["inflight_turn"]),
             "background": server._final_response_text(result), "btw": side_question._answer_via_fork(None, "why?", [])}
    if stopped:
        assert shown.pop("resume") == "None"
    assert status == ("interrupted" if stopped else "error")
    assert all(text.split()[0] in value for value in shown.values()), shown
    assert [where for where, value in shown.items() if BODY in value] == []


def test_what_the_model_wrote_before_the_error_is_kept(client, session):
    from agent.turn_recovery import _with_delivered_partial

    answer = "Set API_KEY=your-key-goes-here, then open https://docs.test/a?code=intro"
    reply, partial = _with_delivered_partial(f"The provider failed: {LEAK}", LEAK, answer)
    turn = server._TurnRun(agent=None, one_turn_restore=None, terminal_callback=None, receipt_committed=False)
    turn.result = {"final_response": reply, "error": LEAK, "failed": True, "partial": partial}
    payload, _raw, _status = server._complete_turn_payload(session, turn, None, 80)

    assert payload["text"].startswith(f"{answer}\n\nThe provider failed: 401 for key") and BODY not in str(payload)


@pytest.mark.parametrize("text", FORMS.values(), ids=FORMS.keys())
def test_the_error_card_text_hides_the_credential(client, session, text):
    """``error_surface.message`` repeats the error for a refused request; Desktop shows it as the card's body."""
    from agent.conversation_loop import _failed_turn_display_metadata

    result = {"final_response": "", "error": text, "failed": True, "failure_reason": "persistent_rejected"}
    turn = server._TurnRun(agent=None, one_turn_restore=None, terminal_callback=None, receipt_committed=False)
    turn.result = result
    payload, _raw, _status = server._complete_turn_payload(session, turn, None, 80)
    stored = _failed_turn_display_metadata(types.SimpleNamespace(provider="p", model="m"), result)
    old_row = {"role": "assistant", "content": "The turn failed.", "display_kind": "failed_turn",
               "display_metadata": {"error": text, "error_surface": {"code": "persistent_rejected", "message": text}}}
    (replayed,) = server._history_to_messages([old_row])

    surfaces = {"live": payload["error_surface"], "resume": session["inflight_turn"]["error_surface"],
                "stored": stored["error_surface"], "replayed": replayed["display_metadata"]["error_surface"]}
    assert all(s["message"].startswith(text.split()[0]) for s in surfaces.values()), surfaces
    assert [where for where, s in surfaces.items() if BODY in str(s)] == []
    assert old_row["display_metadata"]["error_surface"]["message"] == text


def test_a_plan_limit_card_hides_the_credential_in_both_copies(client):
    from agent.error_surface import build_error_surface_from_result

    limit = {"gauge_id": "day", "scope": "all", "limit_name": "daily", "message": LEAK, "suggestions": []}
    surface = build_error_surface_from_result({"error": "402", "failed": True, "failure_reason": "billing",
                                               "usage_window_message": LEAK, "usage_limit": limit})
    assert surface["code"] == "usage_window" and surface["message"].startswith("401 for key")
    assert surface["usage_limit"] == {**limit, "message": surface["message"]} and BODY not in str(surface)
    assert limit["message"] == LEAK


def test_a_stale_provider_card_hides_the_credential(client):
    from agent.error_surface import build_error_surface_from_exception
    from hermes_cli.auth import AuthError

    surface = build_error_surface_from_exception(AuthError(LEAK, code="invalid_provider"))
    assert surface["code"] == "invalid_provider" and surface["message"].startswith("401 for key")
    assert BODY not in str(surface)


@pytest.mark.parametrize("text", FORMS.values(), ids=FORMS.keys())
def test_preview_restart_status_hides_the_credential(client, session, text):
    server._preview_restart_callbacks("sid", "t1")["status_callback"]("lifecycle", f"API failed: {text}")
    (frame,) = client.frames
    assert frame["params"]["type"] == "preview.restart.progress"
    assert frame["params"]["payload"]["text"].startswith("API failed: ") and BODY not in str(frame)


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


@pytest.mark.parametrize("text", FORMS.values(), ids=FORMS.keys())
def test_a_reopened_failed_turn_hides_the_credential(client, text):
    surface = {"code": "usage_window", "message": text, "usage_limit": {"message": text, "scope": "all"}}
    row = {"role": "assistant", "content": "The turn failed.", "display_kind": "failed_turn",
           "display_metadata": {"error": text, "error_surface": surface}}  # as stored by an older version
    (shown,) = server._history_to_messages([row])

    assert shown["display_metadata"]["error"].startswith(text.split()[0])
    masked = shown["display_metadata"]["error"]
    assert shown["display_metadata"]["error_surface"] == {
        "code": "usage_window", "message": masked, "usage_limit": {"message": masked, "scope": "all"}}
    assert BODY not in str(shown)
    # the caller's row is not rewritten
    assert [row["display_metadata"]["error"], surface["message"], surface["usage_limit"]["message"]] == [text] * 3


@pytest.mark.parametrize("text", [
    FORMS["url query"], "x" * 1960 + f" https://user:{BODY}@api.test",  # cut inside the password when stored
], ids=["url query", "long error"])
def test_a_stored_failed_turn_holds_no_credential(client, text):
    from agent.conversation_loop import _failed_turn_display_metadata

    stored = _failed_turn_display_metadata(types.SimpleNamespace(provider="p", model="m"), {"error": text, "failed": True})
    assert stored["error"][:3] == text[:3] and BODY[:8] not in stored["error"]


_CUT_AT_220 = "401 " + "x" * 170 + f" https://user:{BODY}@api.test"  # the cut drops the ``@`` the rule needs


@pytest.mark.parametrize("text", [*FORMS.values(), _CUT_AT_220], ids=[*FORMS, "cut inside the password"])
def test_agent_warnings_hide_the_credential(client, session, monkeypatch, text):
    """A failed compression summary, a failed auxiliary call and a fallback notice reach the client as status text."""
    from unittest.mock import patch

    from agent.compaction.context_compressor import ContextCompressor
    from agent.compaction.conversation_compression import _warn_summary_or_aux_fallback
    from run_agent import AIAgent

    callbacks = server._agent_cbs("sid")
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=100_000):
        compressor = ContextCompressor(model="m", provider="p", quiet_mode=True, protect_first_n=2, protect_last_n=2)
    turns = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"} for i in range(12)]
    with patch("agent.compaction.context_compressor.call_llm", side_effect=RuntimeError(text)):
        compressor.compress(turns, current_tokens=999_999, force=True)
    agent = types.SimpleNamespace(
        context_compressor=compressor, _last_compression_summary_warning=None,
        _emit_warning=lambda message: callbacks["status_callback"]("warn", message),
        _summarize_api_error=lambda exc: str(exc))
    _warn_summary_or_aux_fallback(agent)
    AIAgent._emit_auxiliary_failure(agent, "vision", RuntimeError(text))
    callbacks["status_callback"]("lifecycle", f"Trying fallback after: {text}")
    callbacks["thinking_callback"](f"waiting: {text}")
    callbacks["notice_callback"](types.SimpleNamespace(text=text, level="warn", kind="ttl", ttl_ms=1, key="k", id="k"))

    shown = [f["params"]["payload"]["text"] for f in client.frames]
    assert len(shown) == 5 and all("401" in s or text.split()[0] in s for s in shown), shown
    assert "Compression summary failed" in shown[0] and "Auxiliary vision failed" in shown[1]
    assert [s for s in shown if BODY[:8] in s] == []


def test_ordinary_status_and_notice_text_is_unchanged(client, session):
    text = "Switched to m2 (see https://docs.test/a?page=2), call +14155550123"
    link = "Sign in: https://portal.test/start?code=ABCD"  # an info notice may carry a link the user has to open
    callbacks = server._agent_cbs("sid")
    callbacks["status_callback"]("lifecycle", text)
    callbacks["thinking_callback"](text)
    callbacks["notice_callback"](types.SimpleNamespace(text=link, level="info", kind="sticky", ttl_ms=None, key="k", id="k"))

    assert [f["params"]["payload"]["text"] for f in client.frames] == [text, text, link]


def test_failed_slash_side_effects_hide_the_credential(client, session, monkeypatch):
    def fail(*_a, **_k):
        raise RuntimeError(LEAK)

    monkeypatch.setitem(server._SLASH_MIRRORS, "zzsync", fail)
    shown = {"sync": server._mirror_slash_side_effects("sid", session, "/zzsync")}
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda _session: True)
    for how, control in {"raised": fail, "rejected": lambda *_a, **_k: {"type": "control.error", "message": LEAK}}.items():
        monkeypatch.setattr(server, "_send_compute_host_control", control)
        shown[f"refine {how}"] = server._format_live_refine_output("sid", session, "")
        shown[f"command {how}"] = server._mirror_slash_side_effects("sid", session, "/personality x")

    assert all("401 for key" in text for text in shown.values()), shown
    assert [name for name, text in shown.items() if BODY in text] == []


def test_a_failure_while_reporting_a_failed_turn_hides_the_credential(client, session, monkeypatch, tmp_path, capsys):
    def fail(*_a, **_k):
        raise RuntimeError(LEAK)

    monkeypatch.setattr(server, "_CRASH_LOG", str(tmp_path / "crash.log"))
    monkeypatch.setattr(server, "_emit_terminal_turn_error", fail)
    turn = server._TurnRun(agent=None, one_turn_restore=None, terminal_callback=None, receipt_committed=False)
    server._recover_turn_exception("sid", session, turn, RuntimeError("first"))

    err = capsys.readouterr().err
    assert "terminal error emit failed: RuntimeError: 401 for key" in err and BODY not in err


def test_the_turn_finished_log_line_hides_a_url_key(client):
    detail = server._turn_failure_detail(FORMS["url query"])
    assert "401 for url" in detail and BODY not in detail


def test_a_billing_refusal_hides_the_credential_in_both_copies(client):
    from hermes_cli.nous_billing import BillingError, _raise_for_error

    body = {"error": "role_required", "message": LEAK, "code": "role_required", "recovery": "ask_admin"}
    with pytest.raises(BillingError) as refused:
        _raise_for_error(403, body)
    shown = billing_view._serialize_billing_error(refused.value)

    assert BODY not in str(shown)
    assert shown["message"].startswith("401 for key") and shown["payload"]["message"] == shown["message"]
    assert {**shown["payload"], "message": LEAK} == body == refused.value.payload


@pytest.mark.parametrize("text", FORMS.values(), ids=FORMS.keys())
def test_billing_overviews_and_a_failed_mcp_sign_in_hide_the_credential(client, monkeypatch, text):
    from agent.billing_view import build_billing_state
    from agent.subscription_view import build_subscription_state
    from hermes_cli import nous_billing
    from hermes_constants import get_hermes_home
    from tools.mcp.auth.flows import DashboardOAuthFlow
    from tui_gateway import mcp_oauth_sessions

    def fail(**_k):
        raise nous_billing.BillingError(text)

    monkeypatch.setattr(nous_billing, "get_billing_state", fail)
    monkeypatch.setattr(nous_billing, "get_subscription_state", fail)
    monkeypatch.setattr(mcp_oauth_sessions, "_sessions", {})
    flow = DashboardOAuthFlow(flow_id="flow", server_name="srv", hermes_home=str(get_hermes_home()),
                              redirect_uri="")
    mcp_oauth_sessions.register_flow(flow)
    assert mcp_oauth_sessions.poll_flow("flow", "srv")["error_message"] is None  # still pending
    flow.mark_error(text)
    shown = {
        "billing": billing_view._serialize_billing_state(build_billing_state())["error"],
        "subscription": billing_view._serialize_subscription_state(build_subscription_state())["error"],
        "mcp sign-in": mcp_oauth_sessions.poll_flow("flow", "srv")["error_message"],
    }
    assert all(error.startswith(text.split()[0]) for error in shown.values()), shown
    assert [name for name, error in shown.items() if BODY in error] == []


def test_a_signed_out_billing_overview_reports_no_error(client):
    from agent.billing_view import BillingState
    from agent.subscription_view import SubscriptionState

    assert billing_view._serialize_billing_state(BillingState(logged_in=False))["error"] is None
    assert billing_view._serialize_subscription_state(SubscriptionState(logged_in=False))["error"] is None
