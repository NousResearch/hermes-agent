"""A draining gateway names the work it is waiting on, and the updater's wait prints it.

Before: ``hermes update`` printed "draining (up to 1875s)..." and then nothing for up to 30 minutes
while the gateway waited on one cron job; neither surface said WHAT was being waited on.

★ #171456: a conversation whose session ENDED must stop being named as in-flight work.
  A turn claimed and lost inside ONE epoch kept its row ``started`` forever (the boot-time
  epoch fence only demotes a claim from ANOTHER epoch), so every drain report named the dead
  session, a normal restart waited on it indefinitely, and every admission queued behind it
  stayed blocked. These cases pin the exact scenario: same-epoch turn death + session_reset +
  a restart that must not be blocked.
"""

import json
import threading
import time
from types import SimpleNamespace

import pytest

import cron.scheduler as sched
from gateway.run import GatewayRunner
from gateway.session_state import SessionState
from hermes_cli.update_cmd_drain_report import describe_active_work_unit, drain_progress_reporter
from gateway.status import flush_runtime_status


class _FakeAgent:
    model = "test/model"

    def get_activity_summary(self):
        return {"current_tool": "terminal", "seconds_since_activity": 1.0}


def _runner():
    runner = object.__new__(GatewayRunner)
    runner._restart_requested = True
    runner.adapters = {}
    return runner


def test_draining_status_names_chat_and_cron_units_and_clears_when_running(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = _runner()
    state = SessionState()
    state.turn.agent = _FakeAgent()
    state.turn.started_ts = time.time() - 10
    runner._sessions_map()["telegram:dm:1"] = state
    assert sched.try_register_running_job("job-a")
    try:
        with sched._running_lock:
            sched._running_worker_pids[sched._inflight_key("job-a")] = 4242
        runner._update_runtime_status("draining")
        flush_runtime_status()
        record = json.loads((tmp_path / "gateway_state.json").read_text())
        by_kind = {unit["kind"]: unit for unit in record["active_work"]}
        assert by_kind["chat"]["session"] == "telegram:dm:1" and by_kind["chat"]["current_tool"] == "terminal"
        assert by_kind["cron"]["job_id"] == "job-a" and by_kind["cron"]["pid"] == 4242 and by_kind["cron"]["external"]
        assert record["active_agents"] == len(record["active_work"])
    finally:
        sched.release_running_job("job-a")
    assert sched.get_running_job_details() == []
    runner._update_runtime_status("running")
    flush_runtime_status()
    assert json.loads((tmp_path / "gateway_state.json").read_text())["active_work"] is None


def test_draining_status_names_each_managed_worker_by_session_and_process(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = _runner()
    worker = SimpleNamespace(closed=threading.Event(), process=SimpleNamespace(pid=4343), worker=None)
    runner.session_authority = SimpleNamespace(sessions={}, _managed_workers={"kanban-t_1": worker})
    runner._update_runtime_status("draining")
    flush_runtime_status()
    record = json.loads((tmp_path / "gateway_state.json").read_text())
    managed = [u for u in record["active_work"] if u["kind"] == "managed"]
    assert managed == [{"kind": "managed", "session": "kanban-t_1", "pid": 4343}]
    assert record["active_agents"] == len(record["active_work"])
    assert "kanban-t_1" in describe_active_work_unit(managed[0]) and "4343" in describe_active_work_unit(managed[0])


def test_a_profile_scoped_active_work_answer_names_its_managed_workers():
    from gateway.run_active_work_verb import _profile_units

    worker = SimpleNamespace(closed=threading.Event(), process=SimpleNamespace(pid=4343), worker=(4344, 1.0))
    authority = SimpleNamespace(_managed_workers={"kanban-t_2": worker}, _cron_cancellations={}, _side_agents={})
    runner = SimpleNamespace(_served_profile_homes={"coder": "/h/coder"},
                             session_authorities=SimpleNamespace(for_home=lambda home: authority))
    assert _profile_units(runner, "coder", []) == [{"kind": "managed", "session": "kanban-t_2", "pid": 4344}]


def test_drain_progress_reporter_prints_holder_and_config_knob(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "cron").mkdir()
    (tmp_path / "cron" / "jobs.json").write_text(json.dumps({"jobs": [{"id": "job-a", "name": "nightly-scout"}]}))
    (tmp_path / "gateway_state.json").write_text(json.dumps({
        "pid": 1, "gateway_state": "draining",
        "active_work": [{"kind": "cron", "job_id": "job-a", "pid": 4242, "external": True, "elapsed_s": 95}],
    }))
    out = []
    tick = drain_progress_reporter(tmp_path, budget_s=600, interval_s=0.0, emit=out.append)
    tick()
    report = out[0]
    assert "nightly-scout" in report and "job-a" in report and "4242" in report

    # Pre-fix gateway (no active_work field): the wait still explains itself instead of going silent.
    (tmp_path / "gateway_state.json").write_text(json.dumps({"pid": 1, "gateway_state": "draining"}))
    out.clear()
    tick()
    assert out and out[0].strip()


# ══════════════════════════════════════════════════════════════════════════
# ★ #171456 · a session that ENDED must not be named as in-flight work
# ══════════════════════════════════════════════════════════════════════════
#
# ★ The storage half of this scenario (a claim of an ended session is demoted on recovery,
#   and the admissions queued behind it run again) lives with the admission backend:
#   tests/persistence_sqlite/authority/test_admission_ended_session.py
# ★ What is pinned HERE is the live half: the stamp that made the drain report name it.



def _authority_with_store(tmp_path):
    """An authority with a real persistence handle — the drain report reads the rows."""
    from gateway.session_authority import SessionAuthority
    from gateway.session_persistence import authority_persistence

    authority = object.__new__(SessionAuthority)
    authority.sessions = {}
    authority.persistence = _store_for(tmp_path)
    return authority


def _store_for(tmp_path):
    """A persistence handle over a temporary store."""
    from hermes_constants import set_hermes_home_override
    from persistence import ProfileScope
    from persistence.sqlite import SQLiteBackend
    from persistence_assembly import open_persistence, profile_scope

    set_hermes_home_override(tmp_path)
    scope = profile_scope()
    persistence = open_persistence(scope)
    persistence.ready()
    return persistence


def test_an_ended_session_is_not_named_as_in_flight_work(tmp_path, monkeypatch):
    """★ The live side: a conversation the chat moved past loses its execution stamp, so the
    drain report stops naming it and a restart is not held for it."""
    from gateway.session_runtime_workers import executing_sessions

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    authority = _authority_with_store(tmp_path)

    live = SimpleNamespace(
        route='agent:mei:telegram:dm:1',
        event_stream=SimpleNamespace(
            execution={'authority_epoch': 17, 'execution_generation': 43,
                       'admission_id': 'admission-1'},
            turn_segments=('43', object()),
            lock=threading.RLock()),
        source=None,
        detached=False,
    )
    authority.sessions['s1'] = live

    class _Task:
        def done(self):
            return False

    live.task = _Task()
    # ★ The stamp alone made the session in-flight work.
    assert [sid for sid, _, _ in executing_sessions(authority)] == ['s1']

    # ★ ★ Now the row ends for a deliberate boundary (the conversation is over). Its stamp
    #   can never be finished — nothing can continue that turn — so the drain report stops
    #   naming it, and a restart is not held for it.
    assert _end_the_conversation(authority, 's1', 'session_reset') is True

    assert live.event_stream.execution  # ★ the stamp is still there: the fix does not touch it
    # ★ It is no longer in-flight work → a restart is not held for it.
    assert list(executing_sessions(authority)) == []


def _end_the_conversation(authority, session_id, reason):
    """End the session's row, as a /new or a daily rotation does.

    ★ The row must exist first: the drain report reads it to learn whether the conversation
    is over.
    """
    from gateway.session_persistence import authority_persistence
    store = authority_persistence(authority)
    store.sessions.create(_new_session_spec(session_id))
    store.sessions.end(session_id, reason)
    return True


def _new_session_spec(session_id):
    """A session spec for the row the drain report will read."""
    from persistence.conversation.sessions import NewSession
    return NewSession(session_id=session_id, source='telegram')
