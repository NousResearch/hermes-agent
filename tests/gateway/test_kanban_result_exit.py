"""Canonical Kanban receipts retain the shared one-shot outcome semantics."""
import json
import os
from types import SimpleNamespace

import pytest

from gateway import session_kanban
from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect_closing


def _bound_claim(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    kb.init_db()
    path = kb.kanban_db_path()
    with connect_closing(path) as conn:
        task_id = kb.create_task(conn, title="private fixture", assignee="default")
        task = kb.claim_task(conn, task_id, claimer="private-host:owner")
        assert task is not None
        context = {"db": str(path), "task_id": task_id,
                   "run_id": task.current_run_id, "claim_lock": task.claim_lock}
        with kb.write_txn(conn):
            kb._append_event(conn, task_id, "worker_bound",
                             {"pid": os.getpid(), "claim_lock": task.claim_lock},
                             run_id=task.current_run_id)
    return path, context


@pytest.mark.parametrize(
    "result, expected",
    [
        ({"completed": True}, 0),
        ({"failed": True}, 1),
        ({"partial": True}, 1),
        ({"completed": False}, 1),
        ({"interrupted": True}, 130),
        (None, 1),
        *[({"failed": True, "failure_reason": reason}, kb.KANBAN_RATE_LIMIT_EXIT_CODE)
          for reason in ("rate_limit", "upstream_rate_limit", "billing", "overloaded", "server_error", "timeout")],
        *[({"failed": True, "failure_reason": reason}, kb.KANBAN_TERMINAL_PROVIDER_EXIT_CODE)
          for reason in ("auth", "auth_permanent", "model_not_found", "ssl_cert_verification", "upstream_blocked")],
        *[({"failed": True, "failure_reason": reason}, kb.KANBAN_POLICY_REFUSAL_EXIT_CODE)
          for reason in ("content_policy_blocked", "data_policy_denied", "guardrail_blocked")],
    ],
)
def test_managed_result_persists_exact_worker_exit(tmp_path, monkeypatch, result, expected):
    path, context = _bound_claim(tmp_path, monkeypatch)
    monkeypatch.setattr(session_kanban, "_run_task_turns", lambda *_args: result)
    frame = {"policy": {"kanban_json": json.dumps(context)}}

    assert session_kanban.run_worker_turns(SimpleNamespace(), frame, []) is result
    assert session_kanban.worker_exit_code(path, context) == expected
    assert session_kanban.worker_exit_code(path, context | {"claim_lock": "foreign"}) == 1


@pytest.mark.parametrize("provider", ["openai-codex", "anthropic"])
def test_managed_refusal_records_route_and_reason_under_its_claim(tmp_path, monkeypatch, provider):
    path, context = _bound_claim(tmp_path, monkeypatch)
    result = {"failed": True, "failure_reason": "content_policy_blocked",
              "error": "provider declined (content_filter)"}
    monkeypatch.setattr(session_kanban, "_run_task_turns", lambda *_: result)
    frame = {"policy": {"kanban_json": json.dumps(context)}}
    agent = SimpleNamespace(provider=provider, model="fixture-model")
    session_kanban.run_worker_turns(agent, frame, [])
    with connect_closing(path) as conn:
        event = kb._latest_event(conn, context["task_id"], "worker_policy_refusal", context["run_id"])
        assert event is not None
        assert json.loads(event[0]) == {
            "provider": provider, "model": "fixture-model", "reason": "content_policy_blocked",
            "message": result["error"],
        }


@pytest.mark.parametrize("reason, expected", [
    ("content_policy_blocked", kb.KANBAN_POLICY_REFUSAL_EXIT_CODE),
    ("rate_limit", kb.KANBAN_RATE_LIMIT_EXIT_CODE), ("unknown", 1),
])
def test_managed_goal_followup_stops_on_failed_turn(tmp_path, monkeypatch, reason, expected):
    from unittest.mock import Mock
    from hermes_cli.goals import kanban_loop
    path, context = _bound_claim(tmp_path, monkeypatch)
    context.update(skills=[], context="criteria", goal_mode=True, goal_text="finish the task", goal_max_turns=5)
    failure = {"failed": True, "failure_reason": reason, "error": "provider declined"}
    agent = SimpleNamespace(provider="anthropic", model="fixture-model", session_id="fixture-session",
                            run_conversation=Mock(side_effect=[{"completed": True}, failure]))
    monkeypatch.setattr(session_kanban, "_stored_conversation", lambda _: [])
    judge = Mock(return_value=("continue", "more work", False, None, False))
    monkeypatch.setattr(kanban_loop, "judge_goal", judge)
    frame = {"policy": {"kanban_json": json.dumps(context)}, "text": "task"}
    assert session_kanban.run_worker_turns(agent, frame, []) is failure
    assert agent.run_conversation.call_count == 2  # no judge/re-entry after the failure
    assert judge.call_count == 1
    assert session_kanban.worker_exit_code(path, context) == expected
    with connect_closing(path) as conn:
        assert kb.get_task(conn, context["task_id"]).status == "running"  # dispatcher owns settlement


def _credential_failures():
    from hermes_cli.auth import AuthError
    from hermes_cli.auth_constants import CODEX_RATE_LIMITED_CODE
    wrapped = RuntimeError("agent init failed")
    wrapped.__cause__ = AuthError("refresh revoked", provider="nous", relogin_required=True)
    return [
        (AuthError("quota", provider="openai-codex", code=CODEX_RATE_LIMITED_CODE), kb.KANBAN_RATE_LIMIT_EXIT_CODE),
        (AuthError("relogin", provider="nous", relogin_required=True), kb.KANBAN_TERMINAL_PROVIDER_EXIT_CODE),
        (wrapped, kb.KANBAN_TERMINAL_PROVIDER_EXIT_CODE),
        (RuntimeError("unknown startup failure"), 1),
    ]


@pytest.mark.parametrize("error, expected", _credential_failures())
def test_managed_start_failure_books_the_one_shot_credential_exit(tmp_path, monkeypatch, error, expected):
    """Credentials that fail before any turn (agent construction) keep the one-shot CLI's mapping:
    a quota wall is EX_TEMPFAIL, an explicit re-login is EX_CONFIG, anything else stays 1."""
    path, context = _bound_claim(tmp_path, monkeypatch)
    frame = {"policy": {"kanban_json": json.dumps(context)}}

    session_kanban.record_start_failure(frame, error)
    assert session_kanban.worker_exit_code(path, context) == expected


def test_managed_result_redacts_the_reply_the_worker_log_quotes(tmp_path, monkeypatch):
    """The submitter prints ``last_output`` into the durable worker log (#63594): a secret the
    final reply quotes must be masked before it is booked, like comments and summaries."""
    path, context = _bound_claim(tmp_path, monkeypatch)
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    monkeypatch.setattr(session_kanban, "_run_task_turns",
                        lambda *_args: {"completed": True, "final_response": f"token is {secret}"})
    frame = {"policy": {"kanban_json": json.dumps(context)}}

    session_kanban.run_worker_turns(SimpleNamespace(), frame, [])

    output = session_kanban.worker_result(path, context)["last_output"]
    assert output.startswith("token is ")
    assert secret not in output



_PEM_LINE = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7Zq1W3e"
_PEM = "-----BEGIN PRIVATE KEY-----\n" + "\n".join([_PEM_LINE] * 12) + "\n-----END PRIVATE KEY-----"
_TOKEN_TAIL = "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


@pytest.mark.parametrize("reply, leaked", [
    # 500-char tail starts inside the PEM body: the BEGIN header is cut off.
    ("intro " * 100 + "key:\n" + _PEM, _PEM_LINE),
    # 500-char tail starts inside the token: the ghp_ prefix is cut off.
    ("intro " * 100 + "token ghp_" + _TOKEN_TAIL + " " + "z" * (500 - len(_TOKEN_TAIL) + 4), _TOKEN_TAIL[6:]),
], ids=["pem-header-cut", "token-prefix-cut"])
def test_managed_result_redacts_secrets_straddling_the_tail_cut(tmp_path, monkeypatch, reply, leaked):
    """The booked reply keeps only its last 500 chars; a secret cut by that tail must be masked
    in full first, else its remainder no longer looks like a secret to the redactor (#63594)."""
    path, context = _bound_claim(tmp_path, monkeypatch)
    assert leaked in reply[-500:]
    monkeypatch.setattr(session_kanban, "_run_task_turns",
                        lambda *_args: {"completed": True, "final_response": reply})
    frame = {"policy": {"kanban_json": json.dumps(context)}}

    session_kanban.run_worker_turns(SimpleNamespace(), frame, [])

    output = session_kanban.worker_result(path, context)["last_output"]
    assert len(output) <= 500
    assert leaked not in output
