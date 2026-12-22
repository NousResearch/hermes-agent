"""``subagent.roster``: the sessionless, profile-scoped feed the Desktop sidebar hydrates from."""

import json
import threading
from types import SimpleNamespace

import pytest


_UNSET = object()


@pytest.fixture()
def roster(monkeypatch, tmp_path):
    from agent.subagents import registry as reg
    from agent.subagents.child_run import _register_child
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session
    from tui_gateway import server

    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "parent-a", "tui")
    monkeypatch.setattr(server, "_get_db", lambda: db)
    monkeypatch.setattr(reg, "_active_subagents", {})
    monkeypatch.setattr(reg, "_active_subagents_lock", threading.RLock())

    def register(
        subagent_id,
        *,
        parent="parent-a",
        goal="",
        depth=1,
        started_at=_UNSET,
        status=None,
        child_db=db,
        parent_db=None,
        owner_session_record=None,
    ):
        child = SimpleNamespace(
            _subagent_id=subagent_id,
            _delegate_depth=depth,
            _parent_session_id=parent,
            _session_db=child_db,
        )
        parent_agent = SimpleNamespace(session_id=parent, _session_db=parent_db) if parent_db is not None else None
        _register_child(
            child,
            parent_agent,
            goal,
            owner_session_id=None,
            owner_transport=None,
            owner_session_record=owner_session_record,
        )
        rec = reg._active_subagents[subagent_id]
        if started_at is not _UNSET:
            rec["started_at"] = started_at
        if status is not None:
            rec["status"] = status
        return rec

    def call():
        resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "subagent.roster", "params": {}})
        return {e["session_id"]: e for e in resp["result"]["sessions"]}

    yield register, call, db, tmp_path
    db.close()


def test_roster_reports_live_children_without_an_attached_session(roster):
    """A conversation nobody has open (no live session record, no transport) still reports its running
    top-level children, so its sidebar row can light up after a reload."""
    register, call, _db, _home = roster
    register("c1", parent="parent-a", goal="First task", depth=1, started_at=10.0)
    register("c2", parent="parent-a", goal="Second task", depth=1, started_at=20.0)
    register("g1", parent="child-x", goal="Nested grandchild", depth=2, started_at=15.0)

    assert call() == {
        "parent-a": {
            "session_id": "parent-a",
            "subagents": 2,
            "background": 0,
            "tasks": [
                {"subagent_id": "c1", "goal": "First task", "status": "running", "started_at": 10.0},
                {"subagent_id": "c2", "goal": "Second task", "status": "running", "started_at": 20.0},
            ],
        }
    }


def test_roster_omits_conversations_stored_in_another_profile(roster):
    """One process serves several profiles: a child whose conversation is not in the requested
    profile's state.db is never reported, so its session id and task label do not leak across profiles."""
    register, call, _db, _home = roster
    register("c1", parent="other-profile-sid", goal="Foreign task", depth=1)

    assert json.dumps(call()) == "{}"


def test_roster_resolves_a_background_process_route_key_to_its_stored_conversation(roster, monkeypatch):
    """On the gateway path a ``terminal(background=true)`` process carries the conversation's ROUTE
    (``agent:main:local:dm:...``) as its ``session_key``, not the stored id; the roster still reports it
    under the stored conversation that route belongs to, so a background-only row lights after a reload."""
    from terminal_backends.process_registry import ProcessSession, process_registry
    from tests.fixtures.storage_seed import seed_session
    from tui_gateway import server

    _register, call, _db, _home = roster
    route = "agent:main:local:dm:desktop-chat-1"
    seed_session(server._get_db(), "local-abc123", "local", session_key=route)
    proc = ProcessSession(id="proc_route", command="sleep 90", session_key=route)
    monkeypatch.setattr(process_registry, "list_sessions", lambda **_: [{"session_id": proc.id}])
    monkeypatch.setattr(process_registry, "get", lambda pid: proc if pid == proc.id else None)

    assert call() == {
        "local-abc123": {"session_id": "local-abc123", "subagents": 0, "background": 1, "tasks": []}
    }


def test_roster_includes_live_top_level_child_tasks_in_start_order(roster):
    """A reloaded or unopened sidebar row's popover gets each running top-level child's id, goal,
    status and start time from the roster, ordered by start time, without leaking grandchildren."""
    register, call, _db, _home = roster
    register("c-late", parent="parent-a", goal="Verify dark contrast", depth=1, started_at=200.0, status="queued")
    register("c-early", parent="parent-a", goal="Audit 14 screens", depth=1, started_at=100.0, status="running")
    register("g1", parent="parent-a", goal="Grandchild internal step", depth=2, started_at=150.0, status="running")

    entry = call()["parent-a"]

    assert entry["subagents"] == 2
    assert entry.get("tasks") == [
        {"subagent_id": "c-early", "goal": "Audit 14 screens", "status": "running", "started_at": 100.0},
        {"subagent_id": "c-late", "goal": "Verify dark contrast", "status": "queued", "started_at": 200.0},
    ]
    assert "Grandchild internal step" not in json.dumps(entry)


def test_roster_normalizes_and_caps_goal_preview_without_exposing_private_fields(roster):
    """Goals are whitespace-collapsed and capped at 220 code points once at registration (trailing
    whitespace never triggers a false ellipsis, and no space sits right before '…'); private stamped
    fields never leak into ``list_active_subagents``."""
    from agent.subagents.registry import list_active_subagents

    register, call, _db, _home = roster
    exact_220 = "a" * 220
    register("exact", parent="parent-a", goal=f"  {exact_220}   \n\t ", started_at=1.0)
    register("over", parent="parent-a", goal=f"{'b' * 218} cd", started_at=2.0)
    register("blank", parent="parent-a", goal=" \n\t  ", started_at=3.0)
    register("collapsed", parent="parent-a", goal="  line 1\n\n\tline   2  ", started_at=4.0)

    tasks = {t["subagent_id"]: t["goal"] for t in call()["parent-a"]["tasks"]}
    assert tasks == {
        "exact": exact_220,
        "over": f"{'b' * 218}…",
        "blank": "",
        "collapsed": "line 1 line 2",
    }
    assert all(len(g) <= 220 for g in tasks.values())

    public = list_active_subagents()
    assert public
    for item in public:
        assert "goal_preview" not in item
        assert "owner_profile_home" not in item


def test_register_child_requires_explicit_ownership_and_survives_derivation_errors(roster):
    """Unbound children without a store, session profile_home or explicit override stamp ``None`` and
    are omitted fail-closed; a broken child store falls through to the parent store without failing
    registration; an explicit context override supplies ownership when no store is attached."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    register, call, db, home = roster

    unbound_rec = register("unbound", parent="parent-a", goal="Unbound task", child_db=None)
    assert unbound_rec["owner_profile_home"] is None
    assert call() == {}

    class _BrokenStore:
        @property
        def db_path(self):
            raise OSError("broken store path")

    recovered = register(
        "recovered", parent="parent-a", goal="Recovered task", child_db=_BrokenStore(), parent_db=db, started_at=5.0,
    )
    assert recovered["owner_profile_home"] is not None

    token = set_hermes_home_override(str(home))
    try:
        scoped = register("scoped", parent="parent-a", goal="Scoped task", child_db=None, started_at=6.0)
    finally:
        reset_hermes_home_override(token)
    assert scoped["owner_profile_home"] == recovered["owner_profile_home"]

    entry = call()["parent-a"]
    assert entry["subagents"] == 2
    assert [t["subagent_id"] for t in entry["tasks"]] == ["recovered", "scoped"]
    assert "Unbound task" not in json.dumps(entry)


def test_roster_never_waits_for_queued_token_totals(roster, monkeypatch):
    """Desktop's sidebar waits for the roster, which reads one stored session per child. With the token writer
    busy (many agents running) each read waited up to 5 s: 48 children took about 245 s. The real writer thread
    stays held mid-batch; each barrier records the budget it would wait (5.0) or takes the committed totals (0.0)."""
    from persistence.sqlite import _holder
    from tests.fixtures.storage_holder import raw_holder
    register, call, db, _home = roster
    for n in range(6):
        register(f"c{n}", parent="parent-a", goal=f"Task {n}", depth=1, started_at=float(n))
    holder, entered, gate, budgets = raw_holder(db), threading.Event(), threading.Event(), []

    def held(*_args):
        entered.set()
        assert gate.wait(60)

    flush = holder.flush_token_counts

    def barrier(timeout=5.0):
        budgets.append(timeout)
        return flush(timeout=min(timeout, 0.01))  # really waits on the held writer, briefly

    monkeypatch.setattr(_holder, "_token_delta_applier", held)
    holder.queue_token_counts("parent-a", input_tokens=1)
    assert entered.wait(10)
    monkeypatch.setattr(holder, "flush_token_counts", barrier)
    try:
        assert call()["parent-a"]["subagents"] == 6
        assert budgets and set(budgets) == {0.0}, f"the roster waited for the token writer {budgets.count(5.0)} times"
    finally:
        gate.set()
