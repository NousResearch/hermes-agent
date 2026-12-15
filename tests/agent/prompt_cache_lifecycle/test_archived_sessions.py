"""An archived chat is neither compacted at the cache edge (ticker or release), nor idle-compacted, nor
kept warm while idle; a live chat keeps all of it."""

from types import SimpleNamespace

import pytest

import agent.prompt_cache_lifecycle as pcl
from agent.prompt_cache_lifecycle import edge


def _agent(row, **over):
    def get_session(session_id):
        if isinstance(row, Exception):
            raise row
        return row

    return SimpleNamespace(session_id="s1", _session_db=SimpleNamespace(get_session=get_session),
                           compression_enabled=True, **over)


@pytest.mark.parametrize("row,retired", [
    ({"archived": 1}, True),
    ({"archived": 0}, False),
    ({}, False),
    (None, False),
    (OSError("locked"), False),
])
def test_only_an_archived_row_retires(row, retired):
    assert edge.session_retired(_agent(row)) is retired


def test_the_real_store_handle_an_agent_holds():
    """``agent.persistence`` (no ``get_session``) over a real database: archive retires, un-archive revives."""
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    store = open_persistence(profile_scope(), eager=True)
    try:
        sid = store.sessions.create(NewSession(session_id="retired-1", source="cli"))
        agent = SimpleNamespace(session_id=sid, _session_db=store, persistence=store)
        assert edge.session_retired(agent) is False
        store.sessions.set_archived(sid, True)
        assert edge.session_retired(agent) is True
        store.sessions.set_archived(sid, False)
        assert edge.session_retired(agent) is False
    finally:
        store.close()


def test_an_idle_sweep_archive_retires_too():
    """The predicate is the row's ``archived`` flag, so a chat the idle sweep archived (``auto_archived``) is
    skipped for idle warming and automatic compaction while the flag remains set."""
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    store = open_persistence(profile_scope(), eager=True)
    try:
        sid = store.sessions.create(NewSession(session_id="swept-1", source="cli"))
        agent = SimpleNamespace(session_id=sid, _session_db=store, persistence=store)
        assert store.maintenance.auto_archive_lineage(sid) is True
        record = store.sessions.get(sid)
        assert (record.archived, record.auto_archived) == (True, True)
        assert edge.session_retired(agent) is True
    finally:
        store.close()


def test_no_store_counts_as_live():
    assert edge.session_retired(SimpleNamespace(session_id="s1")) is False


def test_archive_read_stays_in_the_agents_profile_after_its_handle_closes(tmp_path):
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    sid = "same-id"
    with open_persistence(profile_scope(), eager=True) as launch:
        launch.sessions.create(NewSession(session_id=sid, source="cli"))
        with open_persistence(profile_scope(home=tmp_path / "served"), eager=True) as served:
            served.sessions.create(NewSession(session_id=sid, source="cli"))
            served.sessions.set_archived(sid, True)
            agent = SimpleNamespace(session_id=sid, _session_db=served, persistence=served)
            assert edge.session_retired(agent) is True
        assert edge.session_retired(agent) is True
        assert launch.sessions.list_row(sid).archived is False


def test_managed_worker_checks_its_owners_profile(tmp_path):
    from agent.runtime_session_store import RuntimeSessionStore, WorkerRPC
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    home = tmp_path / "served"
    worker = RuntimeSessionStore(WorkerRPC(home), {"session_id": "worker-chat"}, tmp_path / "outbox")
    try:
        with open_persistence(profile_scope(home=home), eager=True) as owner:
            sid = owner.sessions.create(NewSession(session_id="worker-chat", source="desktop"))
            agent = SimpleNamespace(session_id=sid, _session_db=worker)
            assert edge.session_retired(agent) is False
            owner.sessions.set_archived(sid, True)
            assert edge.session_retired(agent) is True
    finally:
        worker.close()


@pytest.mark.parametrize("releasing", [False, True])
@pytest.mark.parametrize("archived,action", [(1, None), (0, "compact")])
def test_claim_edge_by_archive_flag(monkeypatch, releasing, archived, action):
    monkeypatch.setattr(edge, "_session_gate", lambda agent: None)
    monkeypatch.setattr(edge, "_window_gate", lambda agent, spent, now: None)
    monkeypatch.setattr(edge, "_grew_enough", lambda agent: True)
    monkeypatch.setattr(edge, "_offload_reason", lambda agent, warmer, now: "not_cold")
    warmer = pcl.PromptCacheWarmer(_agent({"archived": archived}))
    warmer._spent = edge._Spent(due_at=0.0, tier_s=3600.0, witness=())
    assert warmer.claim_edge(releasing=releasing, now=1.0) == action


@pytest.mark.parametrize("archived,tool_running,sends", [
    (0, False, True),
    (1, False, False),
    (1, True, True),
])
def test_keep_alive_by_archive_flag(monkeypatch, archived, tool_running, sends):
    warmer = pcl.PromptCacheWarmer(_agent({"archived": archived}, _executing_tools=tool_running))
    run = SimpleNamespace(cancelled=False, awaiting_reply=False, refresh_deadline_at=float("inf"))
    warmer._run = run
    monkeypatch.setattr(warmer, "_stale_reason", lambda run: None)
    stopped = []
    monkeypatch.setattr(warmer, "_stop", lambda reason, **kw: stopped.append(reason))
    assert warmer._may_send(run) is sends
    assert stopped == ([] if sends else ["session archived"])


@pytest.mark.parametrize("archived", [0, 1])
def test_idle_policy_compaction_by_archive_flag(monkeypatch, archived):
    import agent.turn_context_compaction as tcc
    from gateway import run_watchers_idle

    monkeypatch.setattr(tcc, "_codex_native_auto_compaction", lambda agent: False)
    monkeypatch.setattr(tcc, "idle_compaction_admission", lambda *a: object())
    monkeypatch.setattr(tcc, "idle_reference_timestamp", lambda *a: 1.0)
    assert run_watchers_idle.idle_admitted(_agent({"archived": archived}), []) is (not archived)
