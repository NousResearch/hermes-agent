"""Actual local viewer /new -> original queue slot -> owner side worker."""
import asyncio
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tests.gateway.test_local_closed_retirement import _owner, _create, _viewer
from tests.fixtures.storage_seed import seed_messages
from tests.waiting import async_wait_until


def parent(store, sid, *, provider="openai", tools=("memory",)):
    released = threading.Event()
    a = SimpleNamespace(session_id=sid, platform="tui", persistence=store, _session_db=object(),
        _background_review_lock=threading.Lock(), _background_review_workers=set(),
        _session_messages=[], release_clients=released.set, _safe_print=lambda *_: None,
        provider=provider, requested_provider=provider, model="fixture",
        base_url="http://localhost:1234/v1", api_mode="chat_completions",
        valid_tool_names=set(tools), _memory_enabled=True, _user_profile_enabled=False,
        _active_children=[])
    return a, released


async def setup(tmp_path, monkeypatch, *, fresh_provider="openai", fresh_tools=("memory",),
                original_snapshot=None, extra_tools=None, expect_intent=True):
    from agent.review_idle_queue import ReviewIdleQueue
    from agent.review_summary import publish_review_summary
    from gateway import session_tui_side
    from agent import background_review
    runner, authority, store = await _owner(tmp_path, monkeypatch)
    old, new = _create(authority, "old"), _create(authority, "new")
    live = authority.sessions[old.session_id]
    seed_messages(store, old.session_id, {"role":"user","content":"original only"},
                  {"role":"assistant","content":"done"})
    a, released = parent(store, old.session_id)
    a._gateway_session_key = live.route
    runner._agent_cache[live.route] = (a, "fixture")
    monkeypatch.setattr(authority, "agent", lambda ref: a if ref == old else None)
    q = ReviewIdleQueue()
    monkeypatch.setattr(q, "_ensure_thread", lambda: None)
    monkeypatch.setattr("agent.review_idle_queue.QUEUE", q)
    clock = [10.0]
    q._now = lambda: clock[0]
    calls, fresh_parents = [], []
    cfg = {"enabled":True, "defer":"auto"}
    if extra_tools is not None:
        cfg["extra_tools"] = extra_tools
    monkeypatch.setattr("hermes_cli.config.load_config_readonly",lambda:{"auxiliary":{"background_review":cfg}})
    monkeypatch.setattr("tools.context.host_feature_enabled",lambda *a,**k: True)
    monkeypatch.setattr("agent.review_idle_queue.review_targets_managed_local",lambda *a,**k: True)
    monkeypatch.setattr(session_tui_side, "_side_scope",lambda *a,**k:nullcontext())
    def build(authority_, policy_, live_, task_, **kw):
        assert authority_ is authority and live_ is live
        f, _ = parent(store, kw["session_id"], provider=fresh_provider, tools=fresh_tools)
        assert f is not a
        fresh_parents.append(f)
        return f
    monkeypatch.setattr(session_tui_side, "_side_agent",build)
    def spawn(fresh, history, **kw):
        def fake_provider():
            assert kw["explicit"] is False
            if kw["review_run"].begin_request(object()):
                calls.append((fresh.session_id, history))
                publish_review_summary(fresh,["Saved queued note"],owner=kw["review_run"].receipt_owner,store=store)
        return fake_provider, ""
    monkeypatch.setattr(background_review, "spawn_background_review_thread", spawn)
    snapshot = original_snapshot if original_snapshot is not None else [
        {"role":"user","content":"original only"},{"role":"assistant","content":"done"}]
    assert q.enqueue(a, "old-slot", {"messages_snapshot":snapshot,
        "review_memory":True,"review_skills":False,"task_cfg":cfg})
    assert (q._pending["old-slot"].intent is not None) is expect_intent
    await authority.attach(_viewer(), new)
    attached = await authority.attach(_viewer(), old)
    return runner,authority,store,old,new,live,a,released,q,clock,calls,fresh_parents,attached,cfg


async def clean_new(authority, old, new, attached):
    await authority.detach(_viewer(), attached.subscription_id,
                           end_reason="tui_close",reset_to=new.session_id)


async def dispatch(q, clock):
    clock[0] += 9999
    item=q._pop_dispatchable()
    assert item is not None
    await asyncio.to_thread(item.context.run, q._dispatch, item)


@pytest.mark.asyncio
async def test_pending_queue_slot_moves_to_old_owner_not_successor(tmp_path,monkeypatch):
    from gateway.session_review_handoff import preserved_review
    from agent.review_summary import REVIEW_OWNER
    r,authority,store,old,new,live,a,released,q,clock,calls,fresh,attached,cfg=await setup(tmp_path,monkeypatch)
    try:
        await clean_new(authority,old,new,attached)
        lease=preserved_review(live)
        assert lease is not None and not lease.done.is_set()
        item=q._pending["old-slot"]
        assert item.handoff is lease and item.enqueued_at==10.0
        assert item.parent() is None and item.context.get(REVIEW_OWNER) is None
        assert "messages_snapshot" not in item.kwargs and set(item.kwargs["task_cfg"])=={"defer_max_age_s"}
        await async_wait_until(released.is_set,timeout=5,what="old resident released")
        assert lease.agent is None and not calls
        await dispatch(q,clock)
        await async_wait_until(lease.done.is_set,timeout=5,what="queued owner review settles")
        await async_wait_until(lambda:old.session_id not in authority.sessions,timeout=5,what="old owner retires")
        assert len(calls)==1 and calls[0][0]==old.session_id
        assert [m["content"] for m in calls[0][1]]==["original only","done"]
        assert len(store.messages.read_review_summaries(old.session_id))==1
        assert not store.messages.read_review_summaries(new.session_id)
        assert new.session_id in authority.sessions and len(fresh)==1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_stop_of_old_owner_cancels_pending_before_provider(tmp_path,monkeypatch):
    from gateway.session_review_handoff import preserved_review
    r,authority,store,old,new,live,a,released,q,clock,calls,fresh,attached,cfg=await setup(tmp_path,monkeypatch)
    try:
        await clean_new(authority,old,new,attached)
        lease=preserved_review(live)
        await authority.interrupt(_viewer(),new,authority._handle(new).execution_generation)
        assert q.pending_count()==1
        await authority.interrupt(_viewer(),old,authority._handle(old).execution_generation)
        assert lease.done.is_set() and q.pending_count()==0 and not calls and not fresh
        assert not store.messages.read_review_summaries(old.session_id)
    finally:
        await async_wait_until(released.is_set,timeout=5,what="old resident released")
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason",["revision","route","tools","disabled"])
async def test_transferred_review_refuses_changed_owner_contract(tmp_path,monkeypatch,reason):
    from gateway.session_review_handoff import preserved_review
    r,authority,store,old,new,live,a,released,q,clock,calls,fresh,attached,cfg=await setup(
        tmp_path,monkeypatch,fresh_provider="other" if reason=="route" else "openai",
        fresh_tools=("memory","terminal") if reason=="tools" else ("memory",))
    try:
        await clean_new(authority,old,new,attached)
        lease=preserved_review(live)
        if reason=="revision":
            seed_messages(store,old.session_id,{"role":"user","content":"not in original checkpoint"})
        if reason=="disabled":
            cfg["enabled"]=False
        await dispatch(q,clock)
        await async_wait_until(lease.done.is_set,timeout=5,what="refused owner job settles")
        assert not calls and not store.messages.read_review_summaries(old.session_id)
        assert not store.messages.read_review_summaries(new.session_id)
        assert lease.reason in {"revision_changed_or_deleted","route_or_permissions_changed","disabled"}
    finally:
        await async_wait_until(released.is_set,timeout=5,what="old resident released")
        store.close()


@pytest.mark.asyncio
async def test_selected_queue_slot_cannot_run_after_old_stop(tmp_path, monkeypatch):
    from gateway.session_review_handoff import preserved_review
    r,authority,store,old,new,live,a,released,q,clock,calls,fresh,attached,cfg=await setup(tmp_path,monkeypatch)
    try:
        await clean_new(authority,old,new,attached)
        lease=preserved_review(live)
        clock[0]+=9999
        selected=q._pop_dispatchable()
        assert selected.handoff is lease
        await authority.interrupt(_viewer(),old,authority._handle(old).execution_generation)
        await asyncio.to_thread(selected.context.run,q._dispatch,selected)
        assert lease.done.is_set() and not calls and not fresh
        assert q.pending_count()==0 and not q._dispatching
    finally:
        await async_wait_until(released.is_set,timeout=5,what="old resident released")
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason",["snapshot","extra_tools"])
async def test_ineligible_old_queue_is_cancelled_at_new_not_replayed(tmp_path,monkeypatch,reason):
    from gateway.session_review_handoff import preserved_review
    r,authority,store,old,new,live,a,released,q,clock,calls,fresh,attached,cfg=await setup(
        tmp_path,monkeypatch,
        original_snapshot=[{"role":"user","content":"original only"}] if reason=="snapshot" else None,
        extra_tools=["terminal"] if reason=="extra_tools" else None,
        expect_intent=False)
    try:
        await clean_new(authority,old,new,attached)
        assert preserved_review(live) is None
        assert q.pending_count()==0 and a._background_review_closing is True
        assert not calls and not fresh
    finally:
        await async_wait_until(released.is_set,timeout=5,what="old resident released")
        store.close()
