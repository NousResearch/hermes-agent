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
    ],
)
def test_managed_result_persists_exact_worker_exit(tmp_path, monkeypatch, result, expected):
    path, context = _bound_claim(tmp_path, monkeypatch)
    monkeypatch.setattr(session_kanban, "_run_task_turns", lambda *_args: result)
    frame = {"policy": {"kanban_json": json.dumps(context)}}

    assert session_kanban.run_worker_turns(SimpleNamespace(), frame, []) is result
    assert session_kanban.worker_exit_code(path, context) == expected
    assert session_kanban.worker_exit_code(path, context | {"claim_lock": "foreign"}) == 1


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


# --- startup-fatal legibility (unknown_skill incident: two cards died with only
# ``[kanban-worker-exit] rc=1`` and an empty log on the board) -------------------

_GHOST_SKILL = "ghost-pipeline-skill"
_GHOST_PROFILE = "ghost-worker"


def test_unknown_skill_boot_books_named_reason_on_the_card(tmp_path, monkeypatch):
    """GATE: a simulated unknown_skill boot leaves a NAMED reason on the card's event log —
    the offending skill and the assignee profile — not just rc=1 with an empty output."""
    path, context = _bound_claim(tmp_path, monkeypatch)
    context = dict(context, skills=[_GHOST_SKILL], profile=_GHOST_PROFILE)
    # Every forced skill fails to resolve for this profile, as on the live cards.
    monkeypatch.setattr("agent.skill_commands.build_preloaded_skills_prompt",
                        lambda skills, **_kw: ("", [], list(skills)))
    frame = {"policy": {"kanban_json": json.dumps(context)}}

    with pytest.raises(ValueError) as raised:
        session_kanban.run_worker_turns(SimpleNamespace(session_id="s"), frame, [])

    result = session_kanban.worker_result(path, context)
    assert result["exit_code"] == 1
    assert _GHOST_SKILL in result["error"]
    assert _GHOST_PROFILE in result["error"]
    assert result["last_output"] == ""  # a startup fatal has no reply: the error is the reason
    # The raise itself already names the offenders (grep-able token kept as the prefix).
    assert str(raised.value).startswith("kanban_skills_unavailable")
    assert _GHOST_SKILL in str(raised.value) and _GHOST_PROFILE in str(raised.value)


def test_any_startup_fatal_books_named_reason(tmp_path, monkeypatch):
    """The hook is general, not skill-specific: any turn-time fatal names itself on the card."""
    path, context = _bound_claim(tmp_path, monkeypatch)

    def boom(*_args):
        raise RuntimeError("agent construction hit a wall")

    monkeypatch.setattr(session_kanban, "_run_task_turns", boom)
    frame = {"policy": {"kanban_json": json.dumps(context)}}

    with pytest.raises(RuntimeError):
        session_kanban.run_worker_turns(SimpleNamespace(), frame, [])

    assert session_kanban.worker_result(path, context)["error"] == "RuntimeError: agent construction hit a wall"


def test_start_failure_books_the_reason_beside_the_credential_exit(tmp_path, monkeypatch):
    """record_start_failure already booked 75/78/1; it must now also name WHY, on the same event."""
    path, context = _bound_claim(tmp_path, monkeypatch)
    frame = {"policy": {"kanban_json": json.dumps(context)}}

    session_kanban.record_start_failure(frame, RuntimeError("no provider credentials"))

    result = session_kanban.worker_result(path, context)
    assert result["exit_code"] == 1
    assert result["error"] == "RuntimeError: no provider credentials"


def test_startup_reason_redacts_secrets(tmp_path, monkeypatch):
    """The booked reason is card-facing: a secret in an exception message is masked first."""
    path, context = _bound_claim(tmp_path, monkeypatch)
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"

    def boom(*_args):
        raise RuntimeError(f"provider rejected {secret}")

    monkeypatch.setattr(session_kanban, "_run_task_turns", boom)
    frame = {"policy": {"kanban_json": json.dumps(context)}}

    with pytest.raises(RuntimeError):
        session_kanban.run_worker_turns(SimpleNamespace(), frame, [])

    error = session_kanban.worker_result(path, context)["error"]
    assert secret not in error
    assert "provider rejected" in error


def test_submitter_reason_reaches_the_dead_worker_crash_record(tmp_path, monkeypatch, capsys):
    """Board-side half of the gate, chained end to end: the reason the submitter prints
    (exact pinned line) lands in the worker log, and the dead-worker sweep folds it into
    the crashed record — so the retry-then-give-up cycle reads a reason, not
    'exited with code 1' with empty output."""
    from hermes_cli import kanban_worker_client as kwc
    from hermes_cli import kanban_db_dispatch as kbd

    path, context = _bound_claim(tmp_path, monkeypatch)
    reason = f"ValueError: kanban_skills_unavailable: Unknown skill(s): {_GHOST_SKILL}"
    monkeypatch.setattr(session_kanban, "worker_result", lambda *_args: {"exit_code": 1, "error": reason})

    assert kwc._exit_code({"status": "terminal"}, {}, str(path)) == 1
    err = capsys.readouterr().err
    assert err.splitlines()[-1] == f"kanban worker startup failed: {reason}"

    log = kb.worker_log_path(context["task_id"])
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(err + "\n[kanban-worker-exit] rc=1\n", encoding="utf-8")

    dead = kbd._classify_dead_worker(999999, "host:owner", 1, task_id=context["task_id"])

    assert _GHOST_SKILL in dead.error_text
    assert dead.event_payload["worker_output"]
