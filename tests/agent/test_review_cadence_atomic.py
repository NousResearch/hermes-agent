from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import pytest
from agent import background_review as bg, review_signals as rs
from agent.review_idle_queue import ReviewIdleQueue
from persistence_assembly import open_persistence, profile_scope
from persistence.conversation.sessions import NewSession

def make_agent(store, sid, source="kanban", interval=3):
    store.sessions.create(NewSession(session_id=sid, source=source))
    a=SimpleNamespace(session_id=sid,persistence=store,_session_db=store,_persist_disabled=False,
        _skill_nudge_interval=interval,_iters_since_skill=0,valid_tool_names={"skill_manage"})
    rs.load_skill_review_count(a)
    return a

def test_concurrent_short_card_workers_share_only_this_profile(tmp_path, monkeypatch):
    monkeypatch.setattr(bg,"load_background_review_settings",lambda: (True,{}))
    scope=profile_scope(home=tmp_path)
    calls=[]
    def run(worker):
        with open_persistence(scope) as store:
            for n in range(10):
                a=make_agent(store,f"card-{worker}-{n}",interval=10)
                a._iters_since_skill=1
                due,refund=rs.claim_skill_review(a,eligible=True)
                if due:
                    a._spawn_background_review=lambda **kw:calls.append((a.session_id,kw))
                    rs.admit_claimed_review(a,{"messages_snapshot":[a.session_id],"review_skills":True},refund)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run,range(4)))
    assert len(calls)==4
    assert all(kw["messages_snapshot"]==[sid] for sid,kw in calls)
    with open_persistence(scope) as store:
        assert store.state_meta.get(rs.KANBAN_COUNT_KEY)=="0"
    with open_persistence(profile_scope(home=tmp_path/"other")) as other:
        a=make_agent(other,"card-0-0",interval=10);a._iters_since_skill=1
        assert not rs.claim_skill_review(a,eligible=True)[0]
        assert other.state_meta.get(rs.KANBAN_COUNT_KEY)=="1"

@pytest.mark.parametrize("failure",["rejected","raised"])
def test_failed_deferred_admission_refunds_every_coalesced_claim(tmp_path,monkeypatch,failure):
    monkeypatch.setattr(bg,"load_background_review_settings",lambda:(True,{}))
    scope=profile_scope(home=tmp_path);q=ReviewIdleQueue()
    monkeypatch.setattr(q,"_ensure_thread",lambda:None)
    with open_persistence(scope) as store:
        a=make_agent(store,"chat",source="desktop",interval=2)
        def defer(**kw):
            return q.enqueue(a,"chat",kw)
        a._spawn_background_review=defer
        for effort in (2,3):
            a._iters_since_skill=effort
            due,refund=rs.claim_skill_review(a,eligible=True)
            assert due and refund is not None
            assert rs.admit_claimed_review(a,{"messages_snapshot":[effort],"review_skills":True},refund)
        assert q._pending["chat"].kwargs["messages_snapshot"]==[3]
        assert store.state_meta.get(rs.SKILL_COUNT_PREFIX+"chat")=="0"
        def fail(**kw):
            if failure=="raised":raise RuntimeError("no")
            return False
        a._spawn_background_review_now=fail
        q._now=lambda:10**9
        item=q._pop_dispatchable()
        assert item is not None
        if failure=="raised":
            with pytest.raises(RuntimeError):item.context.run(q._dispatch,item)
        else:item.context.run(q._dispatch,item)
        assert not q.has_pending_for(a)
        assert store.state_meta.get(rs.SKILL_COUNT_PREFIX+"chat")=="5"
        rs.load_skill_review_count(a)
        assert a._iters_since_skill==5


def test_rejected_claim_does_not_revive_deleted_session(tmp_path, monkeypatch):
    monkeypatch.setattr(bg, "load_background_review_settings", lambda: (True, {}))
    with open_persistence(profile_scope(home=tmp_path)) as store:
        a = make_agent(store, "doomed", source="desktop", interval=1)
        a._iters_since_skill = 1
        due, refund = rs.claim_skill_review(a, eligible=True)
        assert due and refund is not None
        store.sessions.delete("doomed", media_root=tmp_path)
        refund()
        assert store.state_meta.get(rs.SKILL_COUNT_PREFIX + "doomed") is None
