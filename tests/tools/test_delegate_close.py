"""delegate_task(action="close"): a finished child is retired for good while its history stays readable.

Only the model is scripted: registry, child build, store, dispatch and the durable subagent ledger are real, against
a temp HERMES_HOME.
"""

import json
import weakref
from unittest.mock import MagicMock, patch

from tests.fixtures.storage_read import conversation
from tests.tools.test_delegate_continue import _completion, _parent, _ScriptedModel, _spawn
from tests.tools.test_delegate_resumable import _db_rows, _forget_process_state


def _call(parent, **kw):
    from agent.subagents.spawn import delegate_task
    return json.loads(delegate_task(parent_agent=parent, background=True, **kw))


def test_a_closed_child_refuses_continue_and_steer_even_after_a_restart_but_stays_listed_and_readable():
    model = _ScriptedModel()
    parent = _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        closed_sid, _ = _spawn(parent, "write the parser")
        other_sid, _ = _spawn(parent, "write the lexer")
        session_id = model.turns[0]["session_id"]

        out = _call(parent, action="close", subagent_id=closed_sid)
        assert out["status"] == "closed", out
        assert _call(parent, action="close", subagent_id=closed_sid)["status"] == "already_closed"  # idempotent
        assert _db_rows(parent)[closed_sid][:2] == ("closed", 0)

        for restarted in (False, True):
            if restarted:
                _forget_process_state()  # what a restart loses: only the durable record remains
            refused = _call(parent, action="continue", subagent_id=closed_sid, message="one more thing")
            assert "closed" in refused.get("error", ""), refused
            steer = _call(parent, action="steer", subagent_id=closed_sid, message="change course")
            assert "closed" in steer.get("error", ""), steer
            listed = {e["subagent_id"]: e for e in _call(parent, action="list")["subagents"]}
            assert listed[closed_sid]["status"] == "closed"
            assert listed[closed_sid]["session_id"] == session_id

        # The transcript is untouched and an independent child still continues.
        assert [m["content"] for m in conversation(parent.persistence, session_id)][-1].startswith("done:")
        resumed = _call(parent, action="continue", subagent_id=other_sid, message="now add tests")
        assert resumed.get("status") == "dispatched", resumed
        _completion(resumed["delegation_id"])
    assert len(model.turns) == 3  # the closed child never ran again


def test_close_refuses_a_running_child_until_it_is_stopped():
    from agent.subagents.registry import _register_subagent, _unregister_subagent

    parent = _parent()
    child = MagicMock()
    child._delegate_parent_ref = weakref.ref(parent)
    _register_subagent({"subagent_id": "sa-live", "agent": child, "goal": "long job"})
    try:
        out = _call(parent, action="close", subagent_id="sa-live")
        assert "running" in out.get("error", "") and "stop" in out["error"], out
    finally:
        _unregister_subagent("sa-live", agent=child)
