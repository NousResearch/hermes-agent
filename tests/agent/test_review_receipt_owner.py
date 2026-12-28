from types import SimpleNamespace
import pytest
from agent import background_review as review


def _agent(db=None, callback=None, event_callback=None):
    return SimpleNamespace(
        session_id="origin", _session_db=db, persistence=db._store if db else None, _persist_disabled=False,
        _safe_print=lambda text: None, background_review_callback=callback,
        background_review_event_callback=event_callback, memory_notifications="on",
        _emit_auxiliary_failure=lambda *args: None,
    )


@pytest.mark.parametrize("channel", ["text", "structured", "absent"])
def test_origin_callback_survives_successor_turn(monkeypatch, channel):
    original=[]; successor=[]
    agent=_agent(callback=original.append if channel=="text" else None,
                 event_callback=original.append if channel=="structured" else None)
    run=review.prepare_background_review_run(agent)
    assert run is not None
    successors=[]
    def complete_fork(agent, snapshot, prompt, cfg, run, st, memory, explicit, **kwargs):
        review.finish_background_review_run(agent,run)
        agent.session_id="successor"
        agent.background_review_callback=successor.append
        agent.background_review_event_callback=successor.append
        successors.append(review.prepare_background_review_run(agent))
    monkeypatch.setattr(review,"_run_review_fork",complete_fork)
    monkeypatch.setattr(review,"summarize_background_review_actions",lambda *a, **k: ["Skill 'canary' patched"])
    review._run_review_in_thread(agent,[],"Review",review_run=run)
    assert agent._background_review_run is successors[0]
    assert not successor
    assert len(original)==(0 if channel=="absent" else 1)


def test_receipt_is_display_only_and_survives_reopen(tmp_path):
    from hermes_state import SessionDB
    from persistence.conversation.messages import ConversationRequest, TranscriptView
    from agent.agent_init_session import agent_interface
    path = tmp_path / "state.db"
    db = SessionDB(path)
    try:
        db.create_session("origin", source="desktop")
        db.append_message("origin","user","Check procedure")
        db.append_message("origin","assistant","Done")
        events=[]
        agent=_agent(db, event_callback=events.append)
        store=agent_interface(agent)
        before=store.messages.read_resume_conversations("origin").model
        review._publish_review_summary(agent,["Skill 'canary' patched"])
        assert len(events)==1
        assert events[0]["persisted"] is True
        receipt=events[0]
        resume=store.messages.read_resume_conversations("origin")
        assert resume.model==before
        rows=[m.as_openai_message() for m in resume.display]
        assert rows[-1]["display_kind"]=="review_summary"
        assert rows[-1]["display_metadata"]["review_id"]==receipt["review_id"]
        assert rows[-1]["_row_id"]==receipt["row_id"]
        assert not any(m.as_openai_message().get("display_kind")=="review_summary" for m in store.messages.read_conversation("origin",ConversationRequest(repair_alternation=True)))
        from persistence.conversation.messages import NewMessage
        store.messages.compact("origin", [NewMessage(role="assistant",content="Done")], carried_tail_count=1)
        compacted=store.messages.read_resume_conversations("origin")
        assert len([m for m in compacted.display if m.as_openai_message().get("display_kind")=="review_summary"])==1
        assert not any(m.as_openai_message().get("display_kind")=="review_summary" for m in compacted.model)
        receipts=store.messages.read_review_summaries("origin")
        assert len(receipts)==1 and receipts[0].as_wire_row()["display_metadata"]["review_id"]==receipt["review_id"]
        # The filtered read must not confuse another session's receipt.
        db.create_session("other", source="desktop")
        assert not store.messages.read_review_summaries("other")
        assert not store.messages.read_review_summaries("origin", limit=0)
    finally:
        db.close()
    reopened=SessionDB(path)
    try:
        assert any(row.get("display_kind")=="review_summary" for row in reopened.get_messages("origin", include_compacted=True))
    finally:
        reopened.close()


def test_deferred_review_never_runs_under_successor_runtime(monkeypatch):
    from agent.review_idle_queue import ReviewIdleQueue
    queue = ReviewIdleQueue()
    monkeypatch.setattr(queue,"_ensure_thread",lambda:None)
    agent=_agent()
    calls=[]
    agent._spawn_background_review_now=lambda **kw: calls.append(kw)
    queue.enqueue(agent,"origin",{"messages_snapshot":["old"]})
    pending=queue._pending.pop("origin")
    agent.session_id="successor"
    pending.context.run(queue._dispatch,pending)
    assert not calls


def test_receipt_concurrent_with_compaction_is_not_duplicated(tmp_path):
    from hermes_state import SessionDB
    from persistence.conversation.messages import NewMessage
    db=SessionDB(tmp_path / "state.db")
    try:
        db.create_session("origin", source="desktop")
        db.append_message("origin","user","Check")
        db.append_message("origin","assistant","Done")
        store=db._store
        watermark=store.messages.active_watermark("origin")
        review._publish_review_summary(_agent(db), ["Skill updated"])
        store.messages.compact("origin",[NewMessage(role="assistant",content="Done")],
                               watermark=watermark,carried_tail_count=1)
        resume=store.messages.read_resume_conversations("origin")
        assert len([m for m in resume.display if m.as_openai_message().get("display_kind")=="review_summary"])==1
        assert len(store.messages.read_review_summaries("origin"))==1
        assert not any(m.as_openai_message().get("display_kind")=="review_summary" for m in resume.model)
    finally:
        db.close()


def test_receipt_endpoint_only_reads_exact_requested_profile(tmp_path, monkeypatch):
    import asyncio
    from fastapi import HTTPException
    from hermes_state import SessionDB
    from hermes_cli.web_routers import sessions
    stores={}
    try:
        for profile in ("alpha","beta"):
            home=tmp_path / profile
            home.mkdir()
            db=SessionDB(home / "state.db")
            stores[profile]=db
            db.create_session("same-origin", source="desktop")
            db.append_message("same-origin","user","Private turn")
            agent=_agent(db)
            agent.session_id="same-origin"
            review._publish_review_summary(agent,[f"Skill {profile} updated"])
        def with_db(profile, fn, *, read_only):
            assert read_only
            return fn(stores[profile]._store)
        monkeypatch.setattr(sessions,"_with_db",with_db)
        result=asyncio.run(sessions.get_session_review_summaries("same-origin",profile="beta"))
        assert result["session_id"]=="same-origin"
        assert len(result["messages"])==1
        assert "Skill beta updated" in result["messages"][0]["content"]
        assert "Skill alpha" not in repr(result)
        assert "Private turn" not in repr(result)
        with pytest.raises(HTTPException) as exc:
            asyncio.run(sessions.get_session_review_summaries("same-or",profile="beta"))
        assert exc.value.status_code==404
        # A canonical hosted-room member is not a public direct receipt route.
        hidden = stores["beta"]
        hidden.create_session("hidden-room", source="bot_room")
        room_agent = _agent(hidden)
        room_agent.session_id = "hidden-room"
        review._publish_review_summary(room_agent, ["Member-private review"])
        with pytest.raises(HTTPException) as exc:
            asyncio.run(sessions.get_session_review_summaries("hidden-room",profile="beta"))
        assert exc.value.status_code==404
    finally:
        for db in stores.values(): db.close()


def test_receipt_storage_failure_still_names_origin_not_successor(tmp_path):
    from hermes_state import SessionDB
    from agent.review_summary import capture_owner, publish_review_summary
    db = SessionDB(tmp_path / "state.db")
    try:
        db.create_session("origin", source="desktop")
        events = []
        agent = _agent(db, event_callback=events.append)
        owner = capture_owner(agent)
        agent.session_id = "successor"
        def fail_append(*args, **kwargs):
            raise OSError("fixture disk failure")
        store = SimpleNamespace(scope=owner.scope,
            lineage=SimpleNamespace(resolve_resume_target=lambda sid: sid),
            messages=SimpleNamespace(append=fail_append))
        publish_review_summary(agent, ["Skill updated"], owner=owner, store=store)
        assert events[0]["stored_session_id"] == "origin"
        assert events[0]["persisted"] is False
        assert "row_id" not in events[0]
    finally:
        db.close()
