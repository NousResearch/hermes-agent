"""Tests for manual continuation hints on restart/crash-cut subagent completion notices."""
from __future__ import annotations

import json
import queue
import time
from types import SimpleNamespace

import pytest


def _write_cfg(home, data: dict) -> None:
    (home / "config.yaml").write_text(json.dumps(data), encoding="utf-8")


def _fake_child_run(
    sid: str,
    *,
    status: str,
    stop_cause: str | None = None,
    auto_off: bool = True,
    auto_attempts: int = 0,
    worktree_info: dict | None = None,
    extra: dict | None = None,
):
    child = SimpleNamespace(
        _delegate_durable={
            "db": None,
            "lock": None,
            "flushed": True,
            "cwd": "/tmp",
            "auto": {
                "auto_off": auto_off,
                "auto_attempts": auto_attempts,
                "auto_first_stopped_at": None,
                "unit_id": "deleg_unit",
            },
        },
        _delegation_unit_id="deleg_unit",
        _delegate_stop_cause=stop_cause,
    )
    run = SimpleNamespace(subagent_id=sid, child=child, stop_cause=stop_cause, worktree_info=worktree_info)
    entry = {
        "task_index": 1,
        "status": status,
        "summary": None,
        "error": "interrupted" if status == "interrupted" else None,
        **(extra or {}),
    }
    return run, entry


def test_mixed_batch_crash_recovery_names_cutoff_subagent_id_and_utc_expiry(tmp_path):
    """Mixed batch after crash/restart with auto_resume off: names cut-off child's subagent_id,
    prints absolute UTC expiry from the record (not relative 48h), and mentions worktree only when present."""
    from agent.completion_notices.rendering import format_process_notification
    from agent.runtime_scope import bind_profile_scope
    from agent.subagents.background import recover_abandoned_delegations, restore_undelivered_completions
    from agent.subagents.resumable import AUTO_ON_BOOT, _upsert, _write
    from persistence import DelegationId, SessionId
    from persistence.authority.coordination import OwnerStamp
    from persistence_assembly import open_persistence, profile_scope

    home = tmp_path / "home"
    home.mkdir()
    _write_cfg(home, {"delegation": {"auto_resume": False, "resumable_ttl_hours": 12}})

    with bind_profile_scope(home):
        store = open_persistence(profile_scope(home=home), eager=True)
        try:
            dead_pid = 2**22 + 19
            deleg_id = "deleg_mixed_crash"
            store.coordination.record_delegation_dispatch(
                delegation_id=DelegationId(deleg_id),
                origin_session="telegram:dm:1",
                parent_session_id=SessionId("parent-1"),
                origin_ui_session_id="",
                origin_session_id="parent-1",
                dispatched_at=time.time() - 30,
                owner=OwnerStamp(pid=dead_pid, started_at=1.0),
                task={"is_batch": True, "goals": ["fast", "cut-no-wt", "cut-with-wt"], "task_indexes": [0, 1, 2], "role": "leaf"},
            )
            store.coordination.record_unit_child(
                delegation_id=DelegationId(deleg_id),
                entry={"task_index": 0, "status": "completed", "summary": "fast result"},
            )
            for idx, sid, wt in ((1, "sa-cutoff-nowt", None), (2, "sa-cutoff-wt", {"path": str(tmp_path / "wt")})):
                assert _write(
                    home / "state.db",
                    lambda ledger, _sid=sid, _idx=idx, _wt=wt: _upsert(
                        ledger,
                        _sid,
                        {
                            "subagent_id": _sid,
                            "unit_id": deleg_id,
                            "delegation_id": deleg_id,
                            "task_index": _idx,
                            "session_id": f"child-sess-{_idx}",
                            "cwd": str(tmp_path),
                            "worktree": _wt,
                            "owner_pid": dead_pid,
                            "owner_started_at": 1.0,
                            "owners": ["parent-1"],
                        },
                        state="running",
                        pinned=True,
                        expires_at=time.time() + 12 * 3600,
                        expected=None,
                    ),
                )
            assert recover_abandoned_delegations() == 1
            q: queue.Queue = queue.Queue()
            assert restore_undelivered_completions(q) == 1
            evt = q.get_nowait()
        finally:
            store.close()

    by_idx = {r["task_index"]: r for r in evt["results"]}
    assert by_idx[1]["subagent_id"] == "sa-cutoff-nowt"
    assert by_idx[1]["resume_mode"] == AUTO_ON_BOOT
    assert not by_idx[1].get("waiting_to_resume") and not by_idx[1].get("auto_resume")
    assert by_idx[2]["subagent_id"] == "sa-cutoff-wt" and by_idx[2].get("has_worktree") is True

    expected_utc = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(by_idx[1]["resumable_until"]))
    rendered = format_process_notification(evt)
    assert f"Subagent sa-cutoff-nowt kept its conversation and can be continued until {expected_utc}:" in rendered
    assert "delegate_task(action='continue', subagent_id='sa-cutoff-nowt'" in rendered
    assert "Subagent sa-cutoff-wt kept its conversation and worktree and can be continued until " in rendered
    assert "delegate_task(action='continue', subagent_id='sa-cutoff-wt'" in rendered
    assert rendered.count("action='continue'") == 2


def _recover_running_pair(tmp_path, *, ttl="18", timeout=False):
    from agent.runtime_scope import bind_profile_scope
    from agent.subagents.background import recover_abandoned_delegations, restore_undelivered_completions
    from agent.subagents.resumable import _upsert, _write
    from persistence import DelegationId, SessionId
    from persistence.authority.coordination import OwnerStamp
    from persistence_assembly import open_persistence, profile_scope

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(f"delegation:\n  auto_resume: false\n  resumable_ttl_hours: {ttl}\n", encoding="utf-8")

    with bind_profile_scope(home):
        store = open_persistence(profile_scope(home=home), eager=True)
        try:
            dead_pid = 2**22 + 23
            deleg_id = "deleg_all_cut"
            store.coordination.record_delegation_dispatch(
                delegation_id=DelegationId(deleg_id),
                origin_session="telegram:dm:1",
                parent_session_id=SessionId("parent-2"),
                origin_ui_session_id="",
                origin_session_id="parent-2",
                dispatched_at=time.time() - 30,
                owner=OwnerStamp(pid=dead_pid, started_at=1.0),
                task={"is_batch": True, "goals": ["task a", "task b"], "task_indexes": [0, 1], "role": "leaf"},
            )
            if timeout:  # The worker outlived its timeout and still has a running row.
                store.coordination.record_unit_child(
                    delegation_id=DelegationId(deleg_id), entry={"task_index": 0, "status": "timeout"},
                )
            for idx, sid in ((0, "sa-allcut-a"), (1, "sa-allcut-b")):
                assert _write(
                    home / "state.db",
                    lambda ledger, _sid=sid, _idx=idx: _upsert(
                        ledger,
                        _sid,
                        {
                            "subagent_id": _sid,
                            "unit_id": deleg_id,
                            "delegation_id": deleg_id,
                            "task_index": _idx,
                            "session_id": f"child-allcut-{_idx}",
                            "cwd": str(tmp_path),
                            "owner_pid": dead_pid,
                            "owner_started_at": 1.0,
                            "owners": ["parent-2"],
                        },
                        state="running",
                        pinned=True,
                        expires_at=time.time() + 18 * 3600,
                        expected=None,
                    ),
                )
            assert recover_abandoned_delegations() == 1
            q: queue.Queue = queue.Queue()
            assert restore_undelivered_completions(q) == 1
            return q.get_nowait()
        finally:
            store.close()


def test_no_finished_siblings_crash_recovery_names_actual_subagent_ids(tmp_path):
    from agent.completion_notices.rendering import format_process_notification

    rendered = format_process_notification(_recover_running_pair(tmp_path))
    assert "subagent_id=..." not in rendered
    assert "delegate_task(action='continue', subagent_id='sa-allcut-a'" in rendered
    assert "delegate_task(action='continue', subagent_id='sa-allcut-b'" in rendered
    assert "UTC:" in rendered


def test_recorded_timeout_wins_over_running_worker(tmp_path):
    from agent.completion_notices.rendering import format_process_notification

    evt = _recover_running_pair(tmp_path, timeout=True)
    text = format_process_notification(evt)
    assert "status=timeout" in text
    assert "subagent_id='sa-allcut-a'" not in text + evt["error"]
    assert "subagent_id='sa-allcut-b'" in text


@pytest.mark.parametrize("timeout", [False, True])
@pytest.mark.parametrize("ttl", [".inf", "100000000000000000"])
def test_unrepresentable_expiry_keeps_the_hint_without_a_deadline(tmp_path, timeout, ttl):
    from agent.completion_notices.rendering import format_process_notification

    text = format_process_notification(_recover_running_pair(tmp_path, ttl=ttl, timeout=timeout))
    assert "can be continued: delegate_task(action='continue', subagent_id='sa-allcut-b'" in text


def test_clean_forced_stop_interrupted_batch_includes_continue_hint(tmp_path, monkeypatch):
    """A clean forced stop (status=interrupted from gateway_shutdown) names subagent_id, UTC expiry,
    and includes 'and worktree' only when the child actually ran in one."""
    from agent.completion_notices.rendering import format_process_notification
    from agent.runtime_scope import bind_profile_scope
    from agent.subagents import resumable
    from agent.subagents.background import completion_event

    home = tmp_path / "home"
    home.mkdir()
    _write_cfg(home, {"delegation": {"auto_resume": False, "resumable_ttl_hours": 24}})
    monkeypatch.setattr(resumable, "_flush", lambda _d: True)
    monkeypatch.setattr(resumable, "_child_cwd", lambda _r: str(tmp_path))

    with bind_profile_scope(home):
        run_no_wt, entry_no_wt = _fake_child_run("sa-forced-nowt", status="interrupted", stop_cause="gateway_shutdown")
        resumable.stamp_entry(run_no_wt, entry_no_wt)
        run_wt, entry_wt = _fake_child_run(
            "sa-forced-wt",
            status="interrupted",
            stop_cause="gateway_shutdown",
            worktree_info={"path": str(tmp_path / "wt")},
        )
        entry_wt["task_index"] = 2
        resumable.stamp_entry(run_wt, entry_wt)

        batch_evt, _, silent = completion_event(
            {
                "delegation_id": "deleg_forced_batch",
                "is_batch": True,
                "goals": ["done", "stopped-nowt", "stopped-wt"],
                "dispatched_at": time.time() - 5,
                "completed_at": time.time(),
            },
            {
                "results": [
                    {"task_index": 0, "status": "completed", "summary": "all done"},
                    entry_no_wt,
                    entry_wt,
                ],
            },
            "interrupted",
        )
        assert not silent
        text = format_process_notification(batch_evt)
        assert "Subagent sa-forced-nowt kept its conversation and can be continued until " in text
        assert "Subagent sa-forced-wt kept its conversation and worktree and can be continued until " in text
        assert "UTC: delegate_task(action='continue', subagent_id='sa-forced-nowt'" in text
        assert "UTC: delegate_task(action='continue', subagent_id='sa-forced-wt'" in text
        assert text.count("action='continue'") == 2


def test_all_non_restart_stop_causes_are_byte_for_byte_unchanged(tmp_path, monkeypatch):
    """Non-restart causes (user stop, completed, max_iterations, timeout, rate_limit, billing, auth,
    model_not_found, content_policy, context_overflow, crash error) never get the manual continue hint
    and preserve _failure_recovery_lines verbatim."""
    from agent.completion_notices.rendering import format_process_notification
    from agent.runtime_scope import bind_profile_scope
    from agent.subagents import resumable
    from agent.subagents.background import completion_event

    now = time.time()
    cases = {
        "user_stop": ({"status": "interrupted", "error": "Stopped by user"}, None),
        "completed": ({"status": "completed", "exit_reason": "completed", "summary": "ok"}, None),
        "max_iterations": ({"status": "completed", "exit_reason": "max_iterations", "summary": "part"}, None),
        "timeout": ({"status": "timeout", "error": "timed out", "failure_reason": "timeout"}, None),
        "timeout_plain": ({"status": "timeout", "error": "Subagent timed out after 600s"}, None),
        "rate_limit": ({"status": "failed", "error": "429", "failure_reason": "rate_limit", "failure_resets_at": now + 9000}, None),
        "billing": ({"status": "failed", "error": "402 credits", "failure_reason": "billing"}, None),
        "auth": ({"status": "failed", "error": "401", "failure_reason": "auth"}, None),
        "model_not_found": ({"status": "failed", "error": "404 model", "failure_reason": "model_not_found"}, None),
        "content_policy": ({"status": "failed", "error": "refused", "failure_reason": "content_policy_blocked"}, None),
        "context_overflow": ({"status": "failed", "error": "too long", "failure_reason": "context_overflow"}, None),
        "crash_error": ({"status": "error", "error": "ValueError: x"}, None),
    }

    home = tmp_path / "home"
    home.mkdir()
    _write_cfg(home, {"delegation": {"auto_resume": False, "resumable_ttl_hours": 48}})
    monkeypatch.setattr(resumable, "_flush", lambda _d: True)
    monkeypatch.setattr(resumable, "_child_cwd", lambda _r: str(tmp_path))

    with bind_profile_scope(home):
        for name, (extra, cause) in cases.items():
            run, stamped = _fake_child_run(f"sa-{name}", status=extra["status"], stop_cause=cause, extra=extra)
            baseline = dict(stamped)
            resumable.stamp_entry(run, stamped)
            assert "subagent_id" not in stamped and "resumable_until" not in stamped, name

            rec = {"delegation_id": f"d-{name}", "is_batch": True, "goals": ["ok", name], "dispatched_at": now - 5, "completed_at": now}
            base_evt, _, _ = completion_event(rec, {"results": [{"task_index": 0, "status": "completed", "summary": "ok"}, baseline]}, extra["status"])
            new_evt, _, _ = completion_event(rec, {"results": [{"task_index": 0, "status": "completed", "summary": "ok"}, stamped]}, extra["status"])
            base_text = format_process_notification(base_evt)
            new_text = format_process_notification(new_evt)
            assert new_text == base_text, f"{name}: rendered notice changed!"
            assert "action='continue'" not in new_text, name
            if extra.get("failure_reason") in ("content_policy_blocked", "billing", "auth", "model_not_found", "context_overflow"):
                assert "do not re-dispatch it unchanged" in new_text, name


def test_expired_at_render_time_and_zero_ttl_get_no_continue_hint(tmp_path, monkeypatch):
    """Expired records (compared against current time at render, even if completed_at was earlier)
    and TTL=0 records never print a continue hint."""
    from agent.completion_notices.rendering import format_process_notification
    from agent.runtime_scope import bind_profile_scope
    from agent.subagents import resumable

    now = time.time()
    # Gateway was down 50h: completed_at was before expiry, but now > resumable_until.
    evt = {
        "type": "async_delegation",
        "delegation_id": "deleg_expired",
        "is_batch": True,
        "goals": ["ok", "expired"],
        "completed_at": now - 50 * 3600,
        "results": [
            {"task_index": 0, "status": "completed", "summary": "ok"},
            {
                "task_index": 1,
                "status": "unknown",
                "subagent_id": "sa-expired-1",
                "resume_mode": resumable.AUTO_ON_BOOT,
                "resumable_until": now - 2 * 3600,
            },
        ],
    }
    assert "action='continue'" not in format_process_notification(evt)

    # TTL=0 in config: stamp_entry must not attach subagent_id or resumable_until.
    home = tmp_path / "home"
    home.mkdir()
    _write_cfg(home, {"delegation": {"auto_resume": False, "resumable_ttl_hours": 0}})
    monkeypatch.setattr(resumable, "_flush", lambda _d: True)
    monkeypatch.setattr(resumable, "_child_cwd", lambda _r: str(tmp_path))

    with bind_profile_scope(home):
        run, entry = _fake_child_run("sa-ttl0", status="interrupted", stop_cause="gateway_shutdown")
        resumable.stamp_entry(run, entry)
        assert "resumable_until" not in entry and "subagent_id" not in entry


def test_auto_resume_and_waiting_to_resume_get_no_manual_continue_hint():
    """Children with auto_resume promised, auto_gave_up, or waiting_to_resume never get a manual continue hint."""
    from agent.completion_notices.rendering import format_process_notification
    from agent.subagents.resumable import AUTO_ON_BOOT

    now = time.time()
    for label, slot in (
        (
            "promised",
            {
                "task_index": 1,
                "status": "waiting_to_resume",
                "subagent_id": "sa-auto-1",
                "resume_mode": AUTO_ON_BOOT,
                "resumable_until": now + 24 * 3600,
                "waiting_to_resume": True,
                "auto_resume": {"at": None, "attempt": 1, "max_attempts": 2},
            },
        ),
        (
            "waiting_attempts_exhausted",
            {
                "task_index": 1,
                "status": "waiting_to_resume",
                "subagent_id": "sa-owed-1",
                "resume_mode": AUTO_ON_BOOT,
                "resumable_until": now + 24 * 3600,
                "waiting_to_resume": True,
            },
        ),
        (
            "auto_gave_up",
            {
                "task_index": 1,
                "status": "interrupted",
                "subagent_id": "sa-gaveup-1",
                "resume_mode": AUTO_ON_BOOT,
                "resumable_until": now + 24 * 3600,
                "auto_gave_up": "attempts_exhausted",
            },
        ),
    ):
        evt = {
            "type": "async_delegation",
            "delegation_id": f"deleg_{label}",
            "is_batch": True,
            "goals": ["done", label],
            "completed_at": now,
            "results": [{"task_index": 0, "status": "completed", "summary": "done"}, slot],
        }
        text = format_process_notification(evt)
        assert "action='continue'" not in text, label
