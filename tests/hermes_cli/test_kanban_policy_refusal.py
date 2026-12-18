"""A typed provider refusal parks one attempt, not a crash/restart loop."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.error_classifier import POLICY_REFUSAL_REASONS, classify_api_error
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.turn_exit import turn_exit_code


CYBER_REFUSAL = (
    "This content was flagged for possible cybersecurity risk. "
    "If this seems wrong, try rephrasing your request. To get authorized for "
    "security work, join the Trusted Access for Cyber program."
)


def _refused_result(provider):
    if provider == "openai-codex":
        verdict = classify_api_error(Exception(CYBER_REFUSAL), provider=provider, model="codex")
        return {"failed": True, "completed": False, "failure_reason": verdict.reason.value,
                "error": verdict.message}
    # Exercise the HTTP-200 content_filter path, not an exception-text approximation.
    from agent.transports import get_transport
    from agent.turn_retry_state import TurnRetryState
    from agent.turn_truncation import handle_content_policy_refusal
    import agent.transports.anthropic

    agent = MagicMock()
    agent.provider, agent.model, agent.api_mode = provider, "claude", "anthropic_messages"
    agent._get_transport.return_value = get_transport(agent.api_mode)
    agent._extract_reasoning.return_value = ""
    agent._has_pending_fallback.return_value = False
    agent._try_activate_fallback.return_value = False
    response = SimpleNamespace(content=[], stop_reason="refusal", usage=None, model="claude",
                               stop_details={"type": "refusal", "category": "general_harms"})
    agent._is_anthropic_oauth = False
    assert agent._get_transport().response_finish_reason(response) == "content_filter"
    verdict = handle_content_policy_refusal(
        agent, response, TurnRetryState(), thinking_spinner=None, messages=[], api_messages=[],
        api_kwargs={}, active_system_prompt=None, conversation_history=[], api_call_count=1,
        effective_task_id="t", turn_id="u", api_request_id="r", api_start_time=0.0,
        retry_count=0, max_retries=0,
    )
    assert verdict.action == "return"
    assert verdict.result is not None
    return verdict.result


@pytest.mark.parametrize("provider", ["openai-codex", "anthropic"])
def test_provider_refusal_has_its_own_worker_exit(provider):
    result = _refused_result(provider)
    assert result["failure_reason"] == "content_policy_blocked"
    assert turn_exit_code(result, kanban_worker=False) == 1
    assert turn_exit_code(result, kanban_worker=True) == 77


@pytest.mark.parametrize("reason", sorted(r.value for r in POLICY_REFUSAL_REASONS))
def test_all_typed_policy_reasons_park_but_interruption_still_wins(reason):
    result = {"failed": True, "failure_reason": reason}
    assert turn_exit_code(result, kanban_worker=True) == 77
    assert turn_exit_code({**result, "interrupted": True}, kanban_worker=True) == 130
    assert turn_exit_code({"completed": True, "failure_reason": reason}, kanban_worker=True) == 0


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    kbd._recent_worker_exits.clear()
    kb.init_db()
    return home


@pytest.mark.parametrize("lane", ["ready", "review"])
@pytest.mark.parametrize("witness", ["reaped", "log", "managed"])
def test_refusal_stays_blocked_without_spending_crash_budget(kanban_home, monkeypatch, lane, witness):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="provider refusal", assignee="a", max_retries=10)
        claim = f"{kb._host_prefix()}worker"
        task = kb.claim_task(conn, tid, claimer=claim)
        assert task is not None
        if lane == "review":
            kb.request_review(conn, tid, summary="review me", reviewer="r",
                              expected_run_id=task.current_run_id)
            task = kb.claim_review_task(conn, tid, claimer=claim)
            assert task is not None
        run_id = task.current_run_id
        pid = 71003
        conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (pid, tid))
        details = {"provider": "anthropic", "model": "claude", "reason": "content_policy_blocked",
                   "message": "model declined (content_filter)"}
        kb._append_event(conn, tid, "worker_policy_refusal", details, run_id=run_id)
        conn.commit()
        if witness == "reaped":
            kbd._record_worker_exit(pid, 77 << 8)
        elif witness == "log":
            from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER
            log = kb.worker_log_path(tid)
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(f"{KANBAN_WORKER_EXIT_TRAILER}77 run_id={run_id}\n", encoding="utf-8")
        else:
            from hermes_cli import kanban_owner_recovery
            monkeypatch.setattr(kanban_owner_recovery, "managed_run_exit_code", lambda *_: 77)

        assert tid not in kbd.detect_crashed_workers(conn)
        kb.recompute_ready(conn, failure_limit=100)
        task = kb.get_task(conn, tid)
        assert task is not None and task.last_failure_error is not None
        assert task.status == "blocked"
        assert task.consecutive_failures == 0
        assert task.worker_pid is None and task.claim_lock is None and task.current_run_id is None
        assert "anthropic" in task.last_failure_error and "claude" in task.last_failure_error
        assert "content_filter" in task.last_failure_error
        assert "hermes kanban set-model" in task.last_failure_error
        assert "unblock" in task.last_failure_error
        assert kb.claim_task(conn, tid, claimer=claim) is None
        run = conn.execute("SELECT outcome, metadata FROM task_runs WHERE id=?", (run_id,)).fetchone()
        assert run["outcome"] == "policy_refused"
        assert all(json.loads(run["metadata"])[key] == value for key, value in details.items())
        event = conn.execute("SELECT payload FROM task_events WHERE task_id=? AND kind='policy_refused'",
                             (tid,)).fetchone()
        assert all(json.loads(event[0])[key] == value for key, value in details.items())
        assert conn.execute("SELECT COUNT(*) FROM task_events WHERE task_id=? AND kind='crashed'",
                            (tid,)).fetchone()[0] == 0
        assert kb.board_stats(conn)["by_status"]["blocked"] == 1
        monkeypatch.setattr(kbd, "_profile_exists_fn", lambda: lambda _: True)
        spawn = MagicMock()
        tick = kbd.dispatch_once(conn, spawn_fn=spawn, failure_limit=100)
        spawn.assert_not_called()
        assert tid not in tick.crashed
        kb.unblock_task(conn, tid)
        assert kb.get_task(conn, tid).status == lane


@pytest.mark.parametrize("witness", ["reaped", "managed", "log", "heartbeat_only"])
def test_dispatch_reclaim_keeps_policy_refusal(kanban_home, monkeypatch, witness):
    from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER

    monkeypatch.setattr(kbd, "reap_worker_zombies", list)
    monkeypatch.setattr(kbd, "_kill_fn", lambda _: None)
    monkeypatch.setattr(kbd, "_profile_exists_fn", lambda: lambda _: True)
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda: "normal")
    spawn = MagicMock(return_value=None)
    board = "expired"
    kb.create_board(board)
    with kbc.connect_closing(board=board) as conn:
        tid = kb.create_task(conn, title="refusal", assignee="a")
        other = kb.create_task(conn, title="unrelated stale claim")
        lock = f"{kb._host_prefix()}worker"
        task = kb.claim_task(conn, tid, claimer=lock)
        stale = kb.claim_task(conn, other, claimer=lock)
        assert task is not None and stale is not None
        conn.execute("UPDATE tasks SET worker_pid=71009, claim_expires=1, consecutive_failures=1 WHERE id=?", (tid,))
        conn.execute("UPDATE tasks SET worker_pid=71010, claim_expires=1 WHERE id=?", (other,))
        if witness == "managed":
            # The managed result outranks the submitter in both directions.
            for attempt, pid, code, submitter in ((task, 71009, 77, 1), (stale, 71010, 1, 77)):
                kbd._record_worker_exit(pid, submitter << 8)
                kb._append_event(conn, attempt.id, "worker_result", {"pid": pid, "claim_lock": lock, "exit_code": code},
                                 run_id=attempt.current_run_id)
        elif witness == "reaped":
            kbd._record_worker_exit(71009, 77 << 8)
        else:
            # A stale heartbeat can trigger reclaim with or without an expired lease.
            conn.execute("UPDATE task_runs SET started_at=1 WHERE id=?", (task.current_run_id,))
            if witness == "heartbeat_only":
                conn.execute("UPDATE tasks SET claim_expires=? WHERE id=?", (task.claim_expires, tid))
            # The same trailer is valid only for the matching run on this board.
            for task_id in (tid, other):
                log = kb.worker_log_path(task_id, board=board)
                log.parent.mkdir(parents=True, exist_ok=True)
                log.write_text(f"{KANBAN_WORKER_EXIT_TRAILER}77 run_id={task.current_run_id}\n", encoding="utf-8")
        conn.commit()

        tick = kbd.dispatch_once(conn, board=board, spawn_fn=spawn, failure_limit=100, stale_timeout_seconds=3600)
        row = kb.get_task(conn, tid)
        assert row is not None
        assert (row.status, row.block_kind, row.consecutive_failures) == ("blocked", "needs_input", 1)
        spawn.assert_not_called()
        assert tid in tick.auto_blocked and tid not in tick.crashed
        assert tick.reclaimed == 1
        control = kb.get_task(conn, other)
        assert control is not None and (control.status, control.consecutive_failures) == ("ready", 1)
        outcomes = dict(conn.execute("SELECT id, outcome FROM task_runs"))
        assert outcomes == {task.current_run_id: "policy_refused", stale.current_run_id: "reclaimed"}


@pytest.mark.parametrize("code, status, outcome, failures", [
    (1, "ready", "crashed", 1), (75, "ready", "rate_limited", 0),
])
def test_non_policy_deaths_keep_their_existing_retry_policy(kanban_home, code, status, outcome, failures):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="not a refusal", assignee="a")
        task = kb.claim_task(conn, tid, claimer=f"{kb._host_prefix()}worker")
        assert task is not None
        conn.execute("UPDATE tasks SET worker_pid=71004 WHERE id=?", (tid,))
        conn.commit()
        kbd._record_worker_exit(71004, code << 8)
        crashed = kbd.detect_crashed_workers(conn)
        assert (tid in crashed) is (outcome == "crashed")
        row = kb.get_task(conn, tid)
        assert row is not None
        assert row.status == status and row.consecutive_failures == failures
        assert conn.execute("SELECT outcome FROM task_runs WHERE id=?", (task.current_run_id,)).fetchone()[0] == outcome
        assert kb.claim_task(conn, tid, claimer=f"{kb._host_prefix()}retry") is not None


@pytest.mark.parametrize("mode", ["env", "managed", "stale-run", "stale-claim", "foreign-pid", "delegated"])
def test_refusal_evidence_is_redacted_bounded_and_owned_by_exact_attempt(kanban_home, monkeypatch, mode):
    from agent.delegation_context import non_dispatcher_owned_context
    from hermes_cli.kanban_worker.policy_refusal import record_policy_refusal
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="evidence", assignee="a")
        task = kb.claim_task(conn, tid, claimer=f"{kb._host_prefix()}worker")
        assert task is not None
        conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?",
                     (os.getpid() if mode not in ("managed", "foreign-pid") else 71005, tid))
        if mode == "managed":
            kb._append_event(conn, tid, "worker_bound", {"pid": os.getpid(), "claim_lock": task.claim_lock},
                             run_id=task.current_run_id)
        conn.commit()
        context = {"db": str(kb.kanban_db_path()), "task_id": tid,
                   "run_id": task.current_run_id, "claim_lock": task.claim_lock}
        if mode == "stale-run":
            context["run_id"] = task.current_run_id + 1
        elif mode == "stale-claim":
            context["claim_lock"] = "foreign"
        secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
        result = {"failed": True, "failure_reason": "content_policy_blocked",
                  "error": f"token {secret} " + "x" * 600}
        agent = SimpleNamespace(provider="openai-codex", model="fixture-model")
        if mode == "env":
            for key, name in (("db", "DB"), ("task_id", "TASK"), ("run_id", "RUN_ID"), ("claim_lock", "CLAIM_LOCK")):
                monkeypatch.setenv(f"HERMES_KANBAN_{name}", str(context[key]))
            record_policy_refusal(agent, result)
        elif mode == "delegated":
            with non_dispatcher_owned_context():
                record_policy_refusal(agent, result, context=context)
        else:
            record_policy_refusal(agent, result, context=context)
        event = kb._latest_event(conn, tid, "worker_policy_refusal", task.current_run_id)
        if mode not in ("env", "managed"):
            assert event is None
            return
        assert event is not None
        detail = json.loads(event[0])
        assert secret not in event[0]
        assert len(detail["message"]) <= 240 and detail["message"].startswith("token ")
        assert detail["provider"] == agent.provider and detail["model"] == agent.model
        assert detail["reason"] == result["failure_reason"]


@pytest.mark.parametrize("payload", [None, {"provider": [], "model": 42, "message": {},
                                          "reason": "content_policy_blocked", "pid": "forged"}])
def test_missing_or_malformed_details_cannot_prevent_the_hold(kanban_home, payload):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="missing detail", assignee="a", model_override="pinned-model",
                             provider_override="pinned-provider")
        task = kb.claim_task(conn, tid, claimer=f"{kb._host_prefix()}worker")
        assert task is not None
        conn.execute("UPDATE tasks SET worker_pid=71006 WHERE id=?", (tid,))
        if payload is not None:
            kb._append_event(conn, tid, "worker_policy_refusal", payload, run_id=task.current_run_id)
        conn.commit()
        kbd._record_worker_exit(71006, 77 << 8)
        assert tid not in kbd.detect_crashed_workers(conn)
        row = kb.get_task(conn, tid)
        assert row is not None and row.status == "blocked"
        run = conn.execute("SELECT metadata FROM task_runs WHERE id=?", (task.current_run_id,)).fetchone()
        detail = json.loads(run[0])
        assert detail["provider"] == "pinned-provider" and detail["model"] == "pinned-model"
        assert detail["pid"] == 71006  # no unrecognized evidence keys copied to run metadata


def test_missing_details_redact_the_pinned_route_before_truncation(kanban_home):
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="redacted fallback", assignee="a",
                             model_override="pinned-model", provider_override=secret)
        task = kb.claim_task(conn, tid, claimer=f"{kb._host_prefix()}worker")
        assert task is not None
        conn.execute("UPDATE tasks SET worker_pid=71008 WHERE id=?", (tid,))
        conn.commit()
        kbd._record_worker_exit(71008, 77 << 8)
        assert tid not in kbd.detect_crashed_workers(conn)
        row = kb.get_task(conn, tid)
        assert row is not None and row.last_failure_error is not None
        assert secret not in row.last_failure_error
        metadata = conn.execute("SELECT metadata FROM task_runs WHERE id=?", (task.current_run_id,)).fetchone()[0]
        assert secret not in metadata


@pytest.mark.parametrize("logged_run", ["", " run_id=999999"])
def test_old_refusal_log_does_not_park_a_later_unrelated_crash(kanban_home, logged_run):
    from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="later crash", assignee="a")
        task = kb.claim_task(conn, tid, claimer=f"{kb._host_prefix()}worker")
        assert task is not None
        conn.execute("UPDATE tasks SET worker_pid=71007 WHERE id=?", (tid,))
        conn.commit()
        log = kb.worker_log_path(tid)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(f"{KANBAN_WORKER_EXIT_TRAILER}77{logged_run}\nnext attempt started\n", encoding="utf-8")
        assert tid in kbd.detect_crashed_workers(conn)
        row = kb.get_task(conn, tid)
        assert row is not None and row.status == "ready" and row.consecutive_failures == 1


def test_refusal_log_trailer_identifies_its_attempt(monkeypatch, capsys):
    from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER, exit_single_query
    monkeypatch.setenv("HERMES_KANBAN_TASK", "fixture-task")
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", "123")
    with pytest.raises(SystemExit) as exc:
        exit_single_query(kb.KANBAN_POLICY_REFUSAL_EXIT_CODE)
    assert exc.value.code == 77
    assert f"{KANBAN_WORKER_EXIT_TRAILER}77 run_id=123" in capsys.readouterr().err
