"""A delegate child must never claim its parent's completion as a continuation.

Regression for the completion-routing repro on PR #150198: use the real child
reservation, first-turn metadata writers and the session store, not a stubbed resolver.
"""

import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.prompt_refresh import stamp_prompt_epoch
from persistence import SessionId
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from tests.agent.subagents import test_delegate_transcript_readiness as transcript_readiness
from agent.subagents.spawn import _build_child_agent
from agent.completion_notices.awaiting import release, take_ready
from agent.completion_notices.rendering import format_process_notification
from tui_gateway import server


offline_children = transcript_readiness.offline_children


@pytest.mark.parametrize("event_type", ["completion", "async_delegation"])
@pytest.mark.parametrize("compressed", [False, True], ids=["parent", "compression-tip"])
def test_parent_completion_never_delivered_to_delegate_child(
    tmp_path, monkeypatch, offline_children, event_type, compressed
):
    db = open_persistence(profile_scope(home=tmp_path))
    child = None
    try:
        db.sessions.create(NewSession(session_id=SessionId("parent"), source="desktop"))
        db.messages.append(SessionId("parent"), NewMessage(role="user", content="Delegate an inspection"))
        owner_key = "parent"
        if compressed:
            db.lineage.publish_compression_child(
                SessionId("parent"), CompressionChild(session_id=SessionId("tip"), source="desktop"),
                [NewMessage(role="user", content="Continue the inspection")],
                require_compression_lease=False,
            )
            owner_key = "tip"
        child = _build_child_agent(
            task_index=0, goal="Synthetic inspection", context=None, toolsets=["file"],
            model=None, max_iterations=2, task_count=1,
            parent_agent=transcript_readiness._parent(db, owner_key, lambda *a, **kw: None),
        )
        # On a refreshed profile this precedes _ensure_db_session. Without the
        # writer fix it freezes model_config without _delegate_from.
        stamp_prompt_epoch(child, 17)
        child._ensure_db_session()
        db.messages.append(SessionId(child.session_id), NewMessage(role="assistant", content="Inspection complete"))

        owner = {"session_key": owner_key, "agent": None, "running": False,
                 "history_lock": threading.RLock()}
        child_ui = {"session_key": child.session_id, "agent": None, "running": False,
                    "history_lock": threading.RLock()}
        monkeypatch.setattr(server, "_sessions", {"parent-ui": owner, "child-ui": child_ui})
        # Keep the real profile-aware DB context and resolver; only select the
        # isolated store. No model turn or unrelated delivery ledger is needed.
        monkeypatch.setattr(server, "_get_db", lambda: db)
        submit = Mock(return_value=True)
        emit = Mock()
        monkeypatch.setattr(server, "_run_prompt_submit", submit)
        monkeypatch.setattr(server, "_emit", emit)
        claim = Mock(return_value="claim")
        monkeypatch.setattr("agent.subagents.background.claim_event_delivery", claim)
        monkeypatch.setattr("agent.subagents.background.complete_event_delivery", lambda *a: None)
        registry = SimpleNamespace(completion_queue=queue.Queue(), is_completion_consumed=lambda _sid: False,
                                   completion_routing_lock=threading.RLock())
        event = {"type": event_type, "session_key": "parent"}
        if event_type == "async_delegation":
            # The original tab is gone, so the durable lineage must decide who
            # receives the result; a live origin would bypass the faulty walk.
            event.update(delegation_id="parent-batch", origin_ui_session_id="closed-ui",
                         results=[{"status": "completed", "summary": "Inspection complete"}])
        else:
            event.update(session_id="proc-parent", command="inspect", exit_code=0,
                         completion_reason="exited", output="Inspection complete")

        # Let the delegate's poller see it first, as in the live incident. It
        # must neither emit a status nor inject a turn, and must retain the event.
        deferred = []
        server._notif_handle_ready(
            "child-ui", child_ui, [event], set(), registry, format_process_notification, deferred)
        submit.assert_not_called()
        emit.assert_not_called()
        claim.assert_not_called()
        assert deferred == []
        assert list(registry.completion_queue.queue) == [event]
        assert not child_ui["running"]

        # The parent (or its real compression continuation) must still receive
        # the retained event. This prevents a false fix that merely drops it.
        retained = []
        ready = take_ready(registry.completion_queue, 0)
        try:
            server._notif_handle_ready(
                "parent-ui", owner, ready, set(), registry, format_process_notification, retained)
        finally:
            release(ready)
        submit.assert_called_once()
        assert submit.call_args.args[1] == "parent-ui"
        assert submit.call_args.args[2] is owner
        assert "Inspection complete" in submit.call_args.args[3]
        assert retained == []
        assert registry.completion_queue.empty()
    finally:
        if child is not None:
            child.close()
        db.close()
