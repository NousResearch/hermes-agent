"""A detached unit's owner dies mid-batch: recovery replays only what the meeting boundary allows (WORK-043).

Over the real SQLite store: a finished meeting child is recorded on the unit row before the unit joins, and the
recovery event carries recorded results plus live transcript tails into the parent. The parent must be tagged
before that recorded summary exists, and a meeting child's transcript tail never rides the event. Ordinary
children keep their summary and tail.
"""

import queue
import time
from types import SimpleNamespace

from agent import meeting_recall
from agent.subagents import background as ad
from agent.subagents.batch import _record_finished_child
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope


def test_owner_death_after_a_meeting_child_finished_keeps_its_text_out_of_unrelated_search(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    tails = {}
    for index, text in (("0", "BOARD_TAIL"), ("1", "ORDINARY_TAIL"), ("2", "AUDIT_TAIL")):
        path = tmp_path / f"task-{index}.log"
        path.write_text(f"kickoff\n{text}\n", encoding="utf-8")
        tails[index] = str(path)
    with open_persistence(profile_scope(home=home)) as db:
        for sid, parent in (("parent", None), ("meet", "parent"), ("plain", "parent"), ("meet2", "parent"),
                            ("other", None)):
            db.sessions.create(NewSession(session_id=sid, source="cli", parent_session_id=parent))
        meeting_recall.mark_meeting(db, "meet", meeting_id="board", workspace="acme")
        meeting_recall.mark_meeting(db, "meet2", meeting_id="audit", workspace="acme")
        ad._persist_dispatch({
            "delegation_id": "unit-1", "parent_session_id": "parent", "dispatched_at": time.time(),
            "goal": "3 tasks", "goals": ["a", "b", "c"], "is_batch": True, "task_indexes": [0, 1, 2],
            "task_transcripts": tails, "task_sessions": {"0": "meet", "1": "plain", "2": "meet2"}})
        children = [(i, {"goal": g}, SimpleNamespace(session_id=s))
                    for i, g, s in ((0, "a", "meet"), (1, "b", "plain"), (2, "c", "meet2"))]
        batch = SimpleNamespace(unit_id="unit-1", children=children,
                                parent_agent=SimpleNamespace(session_id="parent", _session_db=db))
        _record_finished_child(batch, {"task_index": 0, "status": "completed", "summary": "MEETING_DECISION"}, False)
        _record_finished_child(batch, {"task_index": 1, "status": "completed", "summary": "ORDINARY_RESULT"}, False)
        # Owner dies here: task 2 (a meeting child) is still running; recovery runs in the next process.
        monkeypatch.setattr(ad, "_owner_liveness", lambda: (lambda pid, started: False))
        assert ad.recover_abandoned_delegations() == 1
        q = queue.Queue()
        assert ad.restore_undelivered_completions(q) == 1
        event = q.get_nowait()

        results = {r["task_index"]: r for r in event["results"]}
        assert results[1]["summary"] == "ORDINARY_RESULT"  # ordinary output preserved
        assert "ORDINARY_TAIL" in event["transcript_tails"]["1"]
        assert "AUDIT_TAIL" not in str(event)  # the running child's other meeting is not the parent's
        assert "BOARD_TAIL" in event["transcript_tails"]["0"]  # covered by the tag the parent already carries
        # The recorded meeting summary may reach the parent only because the parent was tagged before it was saved.
        assert results[0]["summary"] == "MEETING_DECISION"
        assert meeting_recall.is_meeting(db, "parent")
        assert not meeting_recall.can_recall(db, "parent", current_session_id="other")


def test_a_child_that_compressed_before_its_meeting_call_keeps_its_tail_out_of_recovery(tmp_path, monkeypatch):
    """The dispatch-time id names the child's first segment; the log keeps growing across compression."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    tails = {}
    for index, text in (("0", "MEETING_NOTE"), ("1", "ORDINARY_TAIL")):
        path = tmp_path / f"task-{index}.log"
        path.write_text(f"kickoff\n{text}\n", encoding="utf-8")
        tails[index] = str(path)
    with open_persistence(profile_scope(home=home)) as db:
        for sid, parent in (("parent", None), ("meet-0", None), ("meet-1", "meet-0"), ("plain-0", None),
                            ("plain-1", "plain-0")):  # *-1 is the compression continuation of *-0
            db.sessions.create(NewSession(session_id=sid, source="cli", parent_session_id=parent))
        meeting_recall.mark_meeting(db, "meet-1", meeting_id="board", workspace="acme")
        ad._persist_dispatch({
            "delegation_id": "unit-3", "parent_session_id": "parent", "dispatched_at": time.time(),
            "goal": "2 tasks", "goals": ["a", "b"], "is_batch": True, "task_indexes": [0, 1],
            "task_transcripts": tails, "task_sessions": {"0": "meet-0", "1": "plain-0"}})
        monkeypatch.setattr(ad, "_owner_liveness", lambda: (lambda pid, started: False))
        assert ad.recover_abandoned_delegations() == 1
        q = queue.Queue()
        assert ad.restore_undelivered_completions(q) == 1
        event = q.get_nowait()
        assert "MEETING_NOTE" not in str(event)
        assert "ORDINARY_TAIL" in event["transcript_tails"]["1"]


def test_a_carry_the_store_refuses_saves_the_structured_refusal_not_the_text(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    with open_persistence(profile_scope(home=home)) as db:
        for sid, parent in (("parent", None), ("meet", "parent")):
            db.sessions.create(NewSession(session_id=sid, source="cli", parent_session_id=parent))
        meeting_recall.mark_meeting(db, "meet", meeting_id="board", workspace="acme")
        ad._persist_dispatch({"delegation_id": "unit-2", "parent_session_id": "parent", "dispatched_at": time.time(),
                              "goal": "2 tasks", "goals": ["a", "b"], "is_batch": True, "task_indexes": [0, 1]})

        class _ReadOnly:
            def __getattr__(self, name):
                return getattr(db, name)

            @property
            def state_meta(self):
                def refuse(key, value):
                    raise OSError("attempt to write a readonly database")
                return SimpleNamespace(list_prefix=db.state_meta.list_prefix, set=refuse)

        batch = SimpleNamespace(unit_id="unit-2", children=[(0, {"goal": "a"}, SimpleNamespace(session_id="meet"))],
                                parent_agent=SimpleNamespace(session_id="parent", _session_db=_ReadOnly()))
        _record_finished_child(batch, {"task_index": 0, "status": "completed", "summary": "MEETING_DECISION",
                                       "error": "MEETING_DECISION"}, False)
        row = next(r for r in db.coordination.list_inflight_delegations() if r.delegation_id == "unit-2")
        assert "MEETING_DECISION" not in str(row.result)
        assert row.result["results"][0]["status"] == "failed" and "withheld" in row.result["results"][0]["summary"]
        assert not meeting_recall.is_meeting(db, "parent")


def test_give_up_reports_only_the_matching_childs_cleared_tail(tmp_path, monkeypatch):
    from agent.subagents.auto_resume import _gave_up_completion
    from persistence import SessionId

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    paths = {}
    for key in ("private", "ordinary"):
        path = tmp_path / key
        path.write_text(f"{key}_tail", encoding="utf-8")
        paths[str(len(paths))] = str(path)
    with open_persistence(profile_scope(home=home)) as db:
        for key in ("parent", "private", "ordinary"):
            db.sessions.create(NewSession(session_id=SessionId(key), source="cli"))
        meeting_recall.mark_meeting(db, "private", meeting_id="board", workspace="acme")
        task = {"task_indexes": [0, 1], "task_transcripts": paths,
                "task_sessions": {"0": "private", "1": "ordinary"}}
        row = {"task": task, "parent_session_id": "parent", "dispatched_at": time.time(),
               "result": {"results": [{"subagent_id": sid, "task_index": i}
                                      for i, sid in enumerate(("a", "b"))]}}

        def report(sid):
            return str(_gave_up_completion({"subagent_id": sid, "unit_id": "unit"}, "expired", row))

        refused = report("a")
        assert "private_tail" not in refused and "ordinary_tail" not in refused
        assert "ordinary_tail" in report("b")
        assert "ordinary_tail" not in report("unknown")
