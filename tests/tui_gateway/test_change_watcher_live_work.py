"""``live_work.changed``: the push that lets a TUI stop polling ``subagent.list`` / ``process.list`` / live
``session.list``. Real process registry and a real store; only the runner's shell is stubbed."""
import shlex
import sys
from types import SimpleNamespace

import pytest

from gateway.session_events import SessionEvents
from persistence_assembly import open_persistence, profile_scope
from terminal_backends.process_registry import process_registry
from tests.fixtures.storage_seed import seed_session
from tui_gateway import server


class _Controls:
    asked: tuple = ()

    def waiting_kinds(self):
        return list(self.asked)


def _live(route):
    return SimpleNamespace(route=route, source=None, controls=_Controls(), event_stream=SessionEvents(),
                           subscribers={"view": object()}, detaching=0, detached=False, task=None)


@pytest.fixture()
def work_watch(tmp_path, monkeypatch):
    store = open_persistence(profile_scope(home=tmp_path))
    seed_session(store, "root", "cli", end_reason="compression")
    seed_session(store, "tip", "cli", parent_session_id="root")
    seed_session(store, "other", "cli")
    authority = SimpleNamespace(
        persistence=store, profile_id=str(tmp_path), agent=lambda ref: None,
        sessions={"tip": _live("route:tip"), "other": _live("route:other")})
    runner = SimpleNamespace(session_authority=authority)
    monkeypatch.setitem(sys.modules, "gateway.run_api", SimpleNamespace(_ACTIVE_RUNNER=runner))
    event = "live_work.changed"
    monkeypatch.setattr(server, "_CHANGE_WATCHES", {event: server._CHANGE_WATCHES[event]})
    for name in ("_change_sigs", "_change_checked_at", "_change_broadcast_at", "_change_backoff"):
        monkeypatch.setattr(server, name, {})
    sent = []
    monkeypatch.setattr(server, "_broadcast_global_event", lambda ev, payload=None: sent.append(payload))
    clock = iter(range(0, 1000, 10))

    def tick():
        sent.clear()
        server._broadcast_watched_changes(now=float(next(clock)))
        return list(sent)

    with store:
        assert tick() == []  # the first sighting seeds
        yield SimpleNamespace(tick=tick, sessions=authority.sessions, tmp_path=tmp_path)


def _spawn(tmp_path, key):
    command = shlex.quote(sys.executable) + " -c " + shlex.quote("import time; time.sleep(60)")
    return process_registry.spawn_local(command, cwd=str(tmp_path), task_id=key, owner_task_id=key, session_key=key)


def test_idle_ticks_send_nothing(work_watch):
    assert [work_watch.tick() for _ in range(3)] == [[], [], []]


def test_a_process_start_output_and_exit_name_only_the_session_that_lists_it(work_watch):
    """Spawned under ``root``, the segment ``tip`` continues by compression."""
    named = [{"roster": False, "session_ids": ["tip"]}]
    proc = _spawn(work_watch.tmp_path, "root")
    try:
        assert work_watch.tick() == named
        assert work_watch.tick() == []
        proc.append_output("built\n")
        assert work_watch.tick() == named
    finally:
        process_registry.kill_process(proc.id)
    assert work_watch.tick() == named


def test_a_process_no_live_session_lists_is_not_announced(work_watch):
    proc = _spawn(work_watch.tmp_path, "gone")
    try:
        assert work_watch.tick() == []
    finally:
        process_registry.kill_process(proc.id)


def test_a_subagent_names_its_owner_through_progress_and_finish(work_watch, monkeypatch):
    from agent.subagents import registry
    monkeypatch.setattr(registry, "_active_subagents", {})
    named = [{"roster": False, "session_ids": ["other"]}]
    record = {"subagent_id": "sa-1", "owner_agent_session_id": "other", "status": "running", "tool_count": 0}
    registry._register_subagent(record)
    assert work_watch.tick() == named
    record["tool_count"] = 1
    assert work_watch.tick() == named
    registry._unregister_subagent("sa-1")
    assert work_watch.tick() == named


def test_turns_questions_and_new_sessions_move_the_roster_only(work_watch):
    roster = [{"roster": True, "session_ids": []}]
    live = work_watch.sessions["tip"]
    live.event_stream.turn_segments = (1, object())
    assert work_watch.tick() == roster
    live.controls.asked = ("approval",)
    assert work_watch.tick() == roster
    live.event_stream.turn_segments = None
    assert work_watch.tick() == roster
    work_watch.sessions["new"] = _live("route:new")
    assert work_watch.tick() == roster


def test_a_queued_prompt_and_a_closing_viewer_move_the_roster(work_watch):
    roster = [{"roster": True, "session_ids": []}]
    live = work_watch.sessions["other"]
    live.task = SimpleNamespace(done=lambda: False)
    assert work_watch.tick() == roster
    live.subscribers, live.detaching = {}, 1
    assert work_watch.tick() == roster
    live.detaching = 0  # the close is stored
    assert work_watch.tick() == roster


def test_the_exit_stamp_is_announced_after_the_exit_flag(work_watch, monkeypatch):
    named = [{"roster": False, "session_ids": ["tip"]}]
    proc = SimpleNamespace(id="p1", session_key="tip", exited=True, exited_at=0.0, exit_code=1, total_output_chars=0)
    monkeypatch.setattr(process_registry, "_running", {"p1": proc})
    assert work_watch.tick() == named
    proc.exited_at = 5.0
    assert work_watch.tick() == named


def test_a_nested_worker_names_the_session_after_its_root_agent_is_gone(work_watch, monkeypatch):
    from agent.subagents import registry
    orchestrator = SimpleNamespace(session_id="orch", _delegate_parent_ref=lambda: None)
    worker = SimpleNamespace(session_id="work", _delegate_parent_ref=lambda: orchestrator)
    record = {"subagent_id": "w", "agent": worker, "owner_agent_session_id": "orch", "tool_count": 0}
    monkeypatch.setattr(registry, "_active_subagents", {
        "o": {"subagent_id": "o", "agent": orchestrator, "owner_agent_session_id": "tip"}, "w": record})
    work_watch.tick()
    record["tool_count"] = 1
    assert work_watch.tick() == [{"roster": False, "session_ids": ["tip"]}]


def test_a_session_nobody_views_is_not_matched(work_watch, monkeypatch):
    from gateway import live_work_changes
    work_watch.sessions["tip"].subscribers = {}
    work_watch.tick()
    read = []
    monkeypatch.setattr(live_work_changes, "session_owner_ids", lambda _a, sid, _l: read.append(sid) or {sid})
    proc = _spawn(work_watch.tmp_path, "tip")
    try:
        assert work_watch.tick() == []
        assert read == ["other"]
    finally:
        process_registry.kill_process(proc.id)


def test_an_unreadable_lineage_tells_every_client(work_watch, monkeypatch, caplog):
    from gateway import live_work_changes

    def broken(*_args):
        raise OSError("disk")
    monkeypatch.setattr(live_work_changes, "session_owner_ids", broken)
    proc = _spawn(work_watch.tmp_path, "root")
    try:
        assert work_watch.tick() == [{"roster": False}]
        assert "unreadable" in caplog.text
    finally:
        process_registry.kill_process(proc.id)
