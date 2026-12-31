"""Tests for manual continuation hints on cut-off / interrupted subagent completion notices."""
from __future__ import annotations

import time
from types import SimpleNamespace

import yaml


def _write_cfg(home, data: dict) -> None:
    (home / "config.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


def _fake_child_run(sid: str, *, status: str, stop_cause: str | None = None, auto_off: bool = True):
    child = SimpleNamespace(
        _delegate_durable={
            "db": None,
            "lock": None,
            "flushed": True,
            "cwd": "/tmp",
            "auto": {
                "auto_off": auto_off,
                "auto_attempts": 0,
                "auto_first_stopped_at": None,
                "unit_id": "deleg_unit",
            },
        },
        _delegation_unit_id="deleg_unit",
        _delegate_stop_cause=stop_cause,
    )
    run = SimpleNamespace(subagent_id=sid, child=child, stop_cause=stop_cause)
    entry = {"task_index": 1, "status": status, "summary": None, "error": "interrupted" if status == "interrupted" else None}
    return run, entry


def test_mixed_batch_crash_recovery_names_cutoff_subagent_id_and_continue_hint(tmp_path):
    """When one sibling finished and one was cut off by a crash/restart with auto_resume off,
    the batch notice names the cut-off child's subagent_id, how to continue it, and the actual TTL."""
    import queue
    from agent.completion_notices.rendering import format_process_notification
    from agent.runtime_scope import bind_profile_scope
    from agent.subagents.background import recover_abandoned_delegations, restore_undelivered_completions
    from agent.subagents.resumable import _upsert, _write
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
                task={"is_batch": True, "goals": ["fast task", "slow task"], "task_indexes": [0, 1], "role": "leaf"},
            )
            store.coordination.record_unit_child(
                delegation_id=DelegationId(deleg_id),
                entry={"task_index": 0, "status": "completed", "summary": "fast result"},
            )
            assert _write(
                home / "state.db",
                lambda ledger: _upsert(
                    ledger,
                    "sa-cutoff-1",
                    {
                        "subagent_id": "sa-cutoff-1",
                        "unit_id": deleg_id,
                        "delegation_id": deleg_id,
                        "task_index": 1,
                        "session_id": "child-sess-1",
                        "cwd": str(tmp_path),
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

    # Must not silently promise auto-resume when delegation.auto_resume is false.
    cutoff_entry = next(r for r in evt["results"] if r["task_index"] == 1)
    assert cutoff_entry.get("subagent_id") == "sa-cutoff-1"
    assert not cutoff_entry.get("waiting_to_resume")
    assert not cutoff_entry.get("auto_resume")

    rendered = format_process_notification(evt)
    assert "sa-cutoff-1" in rendered
    assert "delegate_task(action='continue', subagent_id='sa-cutoff-1'" in rendered
    assert "12h" in rendered and "48h" not in rendered
    # Finished sibling must not get a continue hint.
    assert rendered.count("action='continue'") == 1


def test_clean_forced_stop_interrupted_batch_and_single_task_include_continue_hint(tmp_path, monkeypatch):
    """A clean forced stop (status=interrupted from gateway shutdown) stamps subagent_id and
    retention window so both mixed-batch and single-task notices print the continue hint."""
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
        run, interrupted = _fake_child_run("sa-forced-1", status="interrupted", stop_cause="gateway_shutdown")
        resumable.stamp_entry(run, interrupted)

        # Mixed batch: task 0 completed, task 1 cleanly forced-stopped.
        batch_record = {
            "delegation_id": "deleg_forced_batch",
            "is_batch": True,
            "goals": ["done task", "stopped task"],
            "dispatched_at": time.time() - 5,
            "completed_at": time.time(),
        }
        batch_result = {
            "results": [
                {"task_index": 0, "status": "completed", "summary": "all done"},
                interrupted,
            ],
        }
        batch_evt, _, silent = completion_event(batch_record, batch_result, "interrupted")
        assert not silent
        batch_text = format_process_notification(batch_evt)
        assert "sa-forced-1" in batch_text
        assert "delegate_task(action='continue', subagent_id='sa-forced-1'" in batch_text
        assert "24h" in batch_text and "48h" not in batch_text
        assert batch_text.count("action='continue'") == 1

        # Single-task clean forced stop.
        single_record = {
            "delegation_id": "deleg_forced_single",
            "is_batch": False,
            "goal": "stopped single task",
            "dispatched_at": time.time() - 5,
            "completed_at": time.time(),
        }
        single_evt, _, single_silent = completion_event(single_record, interrupted, "interrupted")
        assert not single_silent
        single_text = format_process_notification(single_evt)
        assert "sa-forced-1" in single_text
        assert "delegate_task(action='continue', subagent_id='sa-forced-1'" in single_text
        assert "24h" in single_text and "48h" not in single_text


def test_user_stopped_child_gets_no_continue_hint(tmp_path, monkeypatch):
    """A child stopped deliberately by a person (/stop or action='stop') must never get a continue hint."""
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
        run, stopped = _fake_child_run("sa-user-stop", status="interrupted", stop_cause="user_stop")
        resumable.stamp_entry(run, stopped)
        assert "subagent_id" not in stopped and "resumable_until" not in stopped

        evt, _, _ = completion_event(
            {"delegation_id": "deleg_user_stop", "is_batch": True, "goals": ["a", "b"], "completed_at": time.time()},
            {"results": [{"task_index": 0, "status": "completed", "summary": "ok"}, stopped]},
            "interrupted",
        )
        text = format_process_notification(evt)
        assert "action='continue'" not in text and "sa-user-stop" not in text


def test_completed_child_gets_no_continue_hint():
    """A completed child never gets a manual continue hint even if subagent metadata is present."""
    from agent.completion_notices.rendering import format_process_notification

    now = time.time()
    evt = {
        "type": "async_delegation",
        "delegation_id": "deleg_done",
        "is_batch": True,
        "goals": ["finished"],
        "completed_at": now,
        "results": [
            {
                "task_index": 0,
                "status": "completed",
                "summary": "finished cleanly",
                "subagent_id": "sa-done-1",
                "resume_mode": "manual",
                "resumable_until": now + 3600,
            }
        ],
    }
    text = format_process_notification(evt)
    assert "action='continue'" not in text


def test_expired_record_and_zero_ttl_get_no_continue_hint(tmp_path, monkeypatch):
    """Expired records (past resumable_until or TTL=0) never print a continue hint."""
    from agent.completion_notices.rendering import format_process_notification
    from agent.runtime_scope import bind_profile_scope
    from agent.subagents import resumable

    now = time.time()
    # 1. Already expired at render time.
    evt = {
        "type": "async_delegation",
        "delegation_id": "deleg_expired",
        "is_batch": True,
        "goals": ["ok", "expired"],
        "completed_at": now,
        "results": [
            {"task_index": 0, "status": "completed", "summary": "ok"},
            {
                "task_index": 1,
                "status": "unknown",
                "subagent_id": "sa-expired-1",
                "resume_mode": "manual",
                "resumable_until": now - 60,
            },
        ],
    }
    assert "action='continue'" not in format_process_notification(evt)

    # 2. TTL=0 in config: stamp_entry must not attach a live resumable_until.
    home = tmp_path / "home"
    home.mkdir()
    _write_cfg(home, {"delegation": {"auto_resume": False, "resumable_ttl_hours": 0}})
    monkeypatch.setattr(resumable, "_flush", lambda _d: True)
    monkeypatch.setattr(resumable, "_child_cwd", lambda _r: str(tmp_path))

    with bind_profile_scope(home):
        run, entry = _fake_child_run("sa-ttl0", status="interrupted", stop_cause="gateway_shutdown")
        resumable.stamp_entry(run, entry)
        assert "resumable_until" not in entry


def test_auto_resume_on_does_not_print_duplicate_manual_continue_hint():
    """When auto_resume already prints its own notice, do not print a second manual continue hint beside it."""
    from agent.completion_notices.rendering import format_process_notification

    now = time.time()
    evt = {
        "type": "async_delegation",
        "delegation_id": "deleg_auto",
        "is_batch": True,
        "goals": ["done", "auto"],
        "completed_at": now,
        "results": [
            {"task_index": 0, "status": "completed", "summary": "done"},
            {
                "task_index": 1,
                "status": "waiting_to_resume",
                "subagent_id": "sa-auto-1",
                "resume_mode": "auto_on_boot",
                "resumable_until": now + 24 * 3600,
                "auto_resume": {"at": None, "attempt": 1, "max_attempts": 2},
            },
        ],
    }
    text = format_process_notification(evt)
    assert "sa-auto-1" in text
    assert "is waiting to resume" in text.lower()
    assert "action='continue'" not in text
