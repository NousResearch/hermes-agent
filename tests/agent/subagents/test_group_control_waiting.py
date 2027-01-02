"""A child that waits to resume by itself belongs to its group and to every id its parent was given, also after a
restart: a stop on any of them means it never starts again."""

import json
from unittest.mock import patch

import pytest

from tests.tools.test_delegate_auto_resume import _AlwaysLimited, _enable, _repo, _scheduler, _settled
from tests.tools.test_delegate_continue import _parent, _ScriptedModel
from tests.tools.test_delegate_resumable import _db_rows

TASKS = [{"goal": "write the parser", "group": " alpha "}, {"goal": "write the lexer", "group": "beta"}]


def _delegate(parent, **kwargs):
    from agent.subagents.spawn import delegate_task
    return json.loads(delegate_task(parent_agent=parent, **kwargs))


def _dispatch(tmp_path, *, transcripts=True):
    """Both children stop on a provider limit that is already over: each is due at the next scheduler tick."""
    from tools.terminal_tool import record_session_cwd
    _enable(independent_completions=True)
    parent = _parent()
    parent._current_task_id = "parent-task"
    record_session_cwd("parent-task", str(_repo(tmp_path, "repo")))
    broken = patch("agent.subagents.live_log.create_live_transcripts", return_value=(None, [None, None], []))
    with patch("run_agent.AIAgent", side_effect=_AlwaysLimited()):
        if transcripts:
            out = _delegate(parent, tasks=[dict(t) for t in TASKS], background=True)
        else:
            with broken:
                out = _delegate(parent, tasks=[dict(t) for t in TASKS], background=True)
        for unit in out["units"]:
            _settled(unit["delegation_id"])
    return parent, out


def _restart(parent):
    """What a new process knows: the store, and nothing in memory."""
    from agent.subagents import registry
    registry._active_subagents.clear()
    registry._recent_subagents.clear()
    return _parent(parent.session_id, db=parent._session_db)


def _tick(parent):
    from agent.subagents.auto_resume import tick
    dispatched = []
    with patch("run_agent.AIAgent", side_effect=_AlwaysLimited()):
        resumed = tick(_scheduler(parent, dispatched), capacity=4)
        for unit in dispatched:
            _settled(unit)
    return resumed


@pytest.mark.parametrize("transcripts", [True, False])
@pytest.mark.parametrize("target, hit", [
    (lambda out: "alpha", [0]),
    (lambda out: out["units"][1]["delegation_id"], [1]),
    (lambda out: out["delegation_id"], [0, 1]),
])
def test_stop_after_a_restart_reaches_the_waiting_children(tmp_path, target, hit, transcripts):
    parent, out = _dispatch(tmp_path, transcripts=transcripts)
    if not transcripts and hit == [1]:
        assert out["units"][1]["delegation_id"] != out["delegation_id"]
    sids, name = out["subagent_ids"], target(out)
    parent = _restart(parent)

    listed = _delegate(parent, action="list", subagent_id=name)
    assert {row["subagent_id"] for row in listed["subagents"]} == {sids[i] for i in hit}
    steered = _delegate(parent, action="steer", subagent_id=name, message="the base moved")
    assert steered["outcomes"] == {"waiting_to_resume": len(hit)}
    stopped = _delegate(parent, action="stop", subagent_id=name)
    assert stopped["outcomes"] == {"will_not_resume": len(hit)} and "worktree" in stopped["note"]
    assert _tick(parent) == [sid for i, sid in enumerate(sids) if i not in hit][:1]
    assert all(_db_rows(parent)[sids[i]][0] == "stopped" for i in hit)


def test_a_resumed_child_still_answers_to_its_group_and_first_call(tmp_path):
    """The scheduler's run has a delegation id of its own, which the parent was never told."""
    parent, out = _dispatch(tmp_path)
    sid = out["subagent_ids"][0]
    parent = _restart(parent)
    assert sid in [*_tick(parent), *_tick(parent)]  # one resume per endpoint and tick
    parent = _restart(parent)
    assert _delegate(parent, action="stop", subagent_id="alpha")["outcomes"] == {"will_not_resume": 1}
    _delegate(parent, action="stop", subagent_id=out["delegation_id"])
    assert _tick(parent) == [] and _tick(parent) == []


def test_a_group_name_used_again_does_not_hide_the_older_waiting_child(tmp_path):
    from agent.subagents import registry
    parent, _out = _dispatch(tmp_path)
    parent = _restart(parent)
    live = type("Child", (), {"_subagent_id": "sa-new", "hard_interrupt": lambda self, *a, **k: True})()
    registry._register_subagent({"subagent_id": "sa-new", "group": "alpha", "status": "running", "agent": live,
                                 "delegation_id": "deleg_new", "owner_agent_session_id": parent.session_id})
    try:
        reply = _delegate(parent, action="stop", subagent_id="alpha")
    finally:
        registry._unregister_subagent("sa-new")
    assert reply["outcomes"] == {"interrupt_requested": 1, "will_not_resume": 1}


def test_a_child_the_parent_continues_after_a_restart_keeps_its_group(tmp_path):
    from agent.subagents import registry
    parent, out = _dispatch(tmp_path)
    sid, parent, seen = out["subagent_ids"][0], _restart(parent), []
    register = registry._register_subagent

    def spy(record):
        register(record)
        seen.append((record.get("group"), out["delegation_id"] in record["delegation_ids"]))
    with patch("run_agent.AIAgent", side_effect=_ScriptedModel()), patch("agent.subagents.child_run._register_subagent", spy):
        again = _delegate(parent, action="continue", subagent_id=sid, message="go on", background=True)
        _settled(again["delegation_id"])
    assert seen and set(seen) == {("alpha", True)}


def test_stop_says_so_when_the_store_cannot_name_the_waiting_children(tmp_path, monkeypatch):
    from agent.subagents import registry
    parent, _out = _dispatch(tmp_path)
    child = type("Child", (), {"_subagent_id": "sa-live", "hard_interrupt": lambda self, *a, **k: True})()
    registry._register_subagent({"subagent_id": "sa-live", "group": "gamma", "status": "running", "agent": child,
                                 "owner_agent_session_id": parent.session_id})
    monkeypatch.setattr("agent.subagents.resumable._write", lambda *_a, on_error=None, **_k: on_error)
    try:
        assert "may still resume" in _delegate(parent, action="stop", subagent_id="gamma")["note"]
    finally:
        registry._unregister_subagent("sa-live")
