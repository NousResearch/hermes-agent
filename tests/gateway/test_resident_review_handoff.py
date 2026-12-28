"""Owner-scoped, process-local admission preservation; no live provider call."""
import threading
from types import SimpleNamespace

import pytest

from tests.gateway.test_local_closed_retirement import _owner, _create, _viewer
from tests.waiting import async_wait_until


def resident(db, sid, *, automatic=True, started=True):
    from agent.background_review import prepare_background_review_run
    from agent.review_lifecycle import finish_review_worker
    from agent.review_summary import publish_review_summary
    released, complete, entered = threading.Event(), threading.Event(), threading.Event()
    fake = SimpleNamespace(session_id=sid, persistence=db, _session_db=object(), _background_review_lock=threading.Lock(),
        _session_messages=[], release_clients=released.set, _safe_print=lambda *_: None,
        _active_children=[], _review_shutdown_timeout_s=8)
    run = prepare_background_review_run(fake, automatic=automatic)
    assert run is not None
    class Child:
        def hard_interrupt(self, *args, **kwargs):
            complete.set()
    def work():
        try:
            if started:
                assert run.begin_request(Child())
            entered.set()
            assert complete.wait(8)
            if not run.cancel_requested.is_set():
                publish_review_summary(fake, ["Saved test note"], owner=run.receipt_owner, store=db)
        finally:
            finish_review_worker(fake, run)
    run.worker_thread = threading.Thread(target=work, daemon=True)
    run.worker_thread.start()
    assert entered.wait(1)
    return fake, run, complete, released


@pytest.mark.asyncio
async def test_clean_new_keeps_admitted_old_review_until_postlude(tmp_path, monkeypatch):
    from gateway.session_review_handoff import preserved_review
    runner, authority, db = await _owner(tmp_path, monkeypatch)
    complete = None
    try:
        old, fresh = _create(authority, "old"), _create(authority, "fresh")
        live = authority.sessions[old.session_id]
        agent, run, complete, released = resident(db, old.session_id)
        monkeypatch.setattr(authority, 'agent', lambda ref: agent if ref == old else None)
        runner._agent_cache[live.route] = (agent, "fixture")
        await authority.attach(_viewer(), fresh)
        attached = await authority.attach(_viewer(), old)
        await authority.detach(_viewer(), attached.subscription_id, end_reason="tui_close", reset_to=fresh.session_id)
        assert authority.sessions[old.session_id] is live
        assert preserved_review(live).agent is agent
        assert not released.is_set()
        assert not run.cancel_requested.is_set()
        assert agent._background_review_closing is True
        assert live.route not in runner._agent_cache
        complete.set()
        await async_wait_until(released.is_set, timeout=5, what="old resources released after review")
        await async_wait_until(lambda: old.session_id not in authority.sessions, timeout=5, what="old owner retires")
        rows = db.messages.read_review_summaries(old.session_id)
        assert any(row.display_kind == "review_summary" for row in rows)
        assert not any(row.display_kind == "review_summary" for row in
                       db.messages.read_review_summaries(fresh.session_id))
        assert fresh.session_id in authority.sessions
    finally:
        if complete is not None: complete.set()
        db.close()


@pytest.mark.asyncio
async def test_stop_of_old_owner_cancels_preserved_worker_not_successor(tmp_path, monkeypatch):
    from gateway.session_review_handoff import preserved_review
    runner, authority, db = await _owner(tmp_path, monkeypatch)
    complete = None
    try:
        old, fresh = _create(authority, "old"), _create(authority, "fresh")
        live = authority.sessions[old.session_id]
        agent, run, complete, released = resident(db, old.session_id)
        monkeypatch.setattr(authority, 'agent', lambda ref: agent if ref == old else None)
        runner._agent_cache[live.route] = (agent, "fixture")
        await authority.attach(_viewer(), fresh)
        attached = await authority.attach(_viewer(), old)
        await authority.detach(_viewer(), attached.subscription_id, end_reason="tui_close", reset_to=fresh.session_id)
        assert preserved_review(live) is not None
        await authority.interrupt(_viewer(), fresh, authority._handle(fresh).execution_generation)
        assert not run.cancel_requested.is_set()
        await authority.interrupt(_viewer(), old, authority._handle(old).execution_generation)
        assert run.cancel_requested.is_set()
        await async_wait_until(released.is_set, timeout=5, what="cancelled old owner released")
    finally:
        if complete is not None: complete.set()
        db.close()


@pytest.mark.parametrize("automatic,started", [(False,True),(True,False)])
def test_does_not_transfer_explicit_or_unstarted_runs(monkeypatch, automatic, started):
    from agent.background_review import prepare_background_review_run
    from agent.review_lifecycle import seal_admitted_automatic_reviews, finish_review_worker
    fake=SimpleNamespace(session_id="old", _background_review_lock=threading.Lock())
    run=prepare_background_review_run(fake,automatic=automatic)
    run.worker_thread=threading.current_thread()
    if started: assert run.begin_request(object())
    assert seal_admitted_automatic_reviews(fake, session_id="old", scope=None)==()
    finish_review_worker(fake,run)


@pytest.mark.asyncio
async def test_bulk_delete_retirement_cancels_preserved_original_worker(tmp_path, monkeypatch):
    from gateway.session_review_handoff import preserved_review
    from gateway.session_mutations import retire_live_sessions
    runner, authority, db = await _owner(tmp_path, monkeypatch)
    complete = None
    try:
        old, fresh = _create(authority, "old"), _create(authority, "fresh")
        live = authority.sessions[old.session_id]
        agent, run, complete, released = resident(db, old.session_id)
        monkeypatch.setattr(authority, 'agent', lambda ref: agent if ref == old else None)
        runner._agent_cache[live.route] = (agent, "fixture")
        await authority.attach(_viewer(), fresh)
        attached = await authority.attach(_viewer(), old)
        await authority.detach(_viewer(), attached.subscription_id, end_reason="tui_close", reset_to=fresh.session_id)
        assert preserved_review(live) is not None
        retire_live_sessions(authority, [old.session_id])
        assert run.cancel_requested.is_set()
        assert old.session_id not in authority.sessions
        assert fresh.session_id in authority.sessions
        await async_wait_until(released.is_set, timeout=5, what="deleted owner resources released")
    finally:
        if complete is not None: complete.set()
        db.close()


@pytest.mark.asyncio
async def test_plain_close_does_not_preserve_worker(tmp_path, monkeypatch):
    from gateway.session_review_handoff import preserved_review
    runner, authority, db = await _owner(tmp_path, monkeypatch)
    complete = None
    try:
        old = _create(authority, "old")
        live = authority.sessions[old.session_id]
        agent, run, complete, released = resident(db, old.session_id)
        monkeypatch.setattr(authority, 'agent', lambda ref: agent)
        runner._agent_cache[live.route] = (agent, "fixture")
        attached = await authority.attach(_viewer(), old)
        await authority.detach(_viewer(), attached.subscription_id, end_reason="tui_close")
        assert preserved_review(live) is None
        await async_wait_until(released.is_set, timeout=5, what="normal close releases cache")
    finally:
        if complete is not None: complete.set()
        db.close()


@pytest.mark.asyncio
async def test_foreign_physical_session_cannot_be_preserved(tmp_path, monkeypatch):
    from gateway.session_review_handoff import preserve_resident_review
    runner, authority, db = await _owner(tmp_path, monkeypatch)
    complete = None
    try:
        old, fresh = _create(authority, "old"), _create(authority, "fresh")
        live = authority.sessions[old.session_id]
        agent, run, complete, released = resident(db, fresh.session_id)
        monkeypatch.setattr(authority, 'agent', lambda ref: agent)
        assert preserve_resident_review(authority, old.session_id, live, old.session_id) is None
        assert not getattr(agent, '_background_review_closing', False)
    finally:
        if complete is not None: complete.set()
        db.close()
