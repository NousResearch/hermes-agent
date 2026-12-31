"""``subagent.roster`` across two profiles served by one process: a background process or live child
lights only the conversation of the profile that owns it, even when the other profile's store holds an
identical route or colliding session id."""

import asyncio
import json
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROUTE = "agent:main:telegram:dm:42"  # unmultiplexed / legacy route: identical in every profile's store


@pytest.fixture()
def two_profiles(tmp_path, monkeypatch):
    from agent import secret_scope
    from agent.subagents import registry as reg
    from persistence_assembly import open_persistence, profile_scope
    from terminal_backends.process_registry import process_registry
    from tests.fixtures.storage_seed import seed_session
    from tui_gateway import launch_profile_policy, server

    launch = tmp_path / "launch-home"
    bot2 = launch / "profiles" / "bot2"
    bot2.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", False)
    monkeypatch.setattr(launch_profile_policy, "_snapshot", None)
    monkeypatch.setattr(server, "_hermes_home", launch)
    monkeypatch.setattr(server, "_served_profile_homes", set())

    launch_db = open_persistence(profile_scope(home=launch))
    seed_session(launch_db, "default-conv", "telegram", session_key=ROUTE)
    bot2_db = open_persistence(profile_scope(home=bot2))
    seed_session(bot2_db, "bot2-legacy", "telegram", session_key=ROUTE)
    seed_session(bot2_db, "bot2-conv", "telegram", session_key="agent:bot2:telegram:dm:42")
    bot2_db.close()
    monkeypatch.setattr(server, "_get_db", lambda: launch_db)
    monkeypatch.setattr(reg, "_active_subagents", {})
    monkeypatch.setattr(reg, "_active_subagents_lock", threading.RLock())

    procs = {}
    monkeypatch.setattr(process_registry, "list_sessions", lambda **_: [{"session_id": k} for k in procs])
    monkeypatch.setattr(process_registry, "get", procs.get)

    def spawn(pid, *, parent="", key=ROUTE):
        from terminal_backends.process_registry import ProcessSession
        procs[pid] = ProcessSession(id=pid, command="sleep 90", session_key=key, parent_session_id=parent)

    def roster(profile=None):
        params = {"profile": profile} if profile else {}
        resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "subagent.roster", "params": params})
        return {e["session_id"]: e["background"] for e in resp["result"]["sessions"]}

    yield spawn, roster
    launch_db.close()


def test_a_stored_parent_id_is_authoritative_across_profiles(two_profiles):
    """The default profile's process names its conversation; the identical legacy route in bot2's store
    must not light bot2's row."""
    spawn, roster = two_profiles
    spawn("proc_default", parent="default-conv")

    assert roster("bot2") == {}
    assert roster() == {"default-conv": 1}
    assert roster("bot2") == {}


def test_route_fallback_is_fenced_to_the_profile_namespace(two_profiles):
    """Without a stored parent id the route decides, but only inside the requested profile's namespace:
    an unnamespaced route is the launch profile's, a namespaced one its own profile's."""
    spawn, roster = two_profiles
    spawn("proc_legacy")
    spawn("proc_bot2", key="agent:bot2:telegram:dm:42")

    assert roster("bot2") == {"bot2-conv": 1}
    assert roster() == {"default-conv": 1}


@pytest.fixture()
def opened(monkeypatch):
    """The profiles whose store a roster call opened."""
    from contextlib import contextmanager

    from tui_gateway import server
    seen, real = [], server._profile_db

    @contextmanager
    def spy(params=None, **kwargs):
        seen.append((params or {}).get("profile") or "launch")
        with real(params, **kwargs) as db:
            yield db

    monkeypatch.setattr(server, "_profile_db", spy)
    return seen


def _child(subagent_id, parent, home):
    from agent.subagents.child_run import _register_child
    _register_child(
        SimpleNamespace(_subagent_id=subagent_id, _delegate_depth=1, _parent_session_id=parent,
                        _session_db=SimpleNamespace(db_path=Path(home) / "state.db")),
        None, "task", owner_session_id=None, owner_transport=None, owner_session_record=None)


def _subagents(profile=None):
    from tui_gateway import server
    resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "subagent.roster",
                                  "params": {"profile": profile} if profile else {}})
    return {e["session_id"]: e["subagents"] for e in resp["result"]["sessions"]}


def test_a_profile_without_children_is_answered_without_opening_its_store(two_profiles, opened):
    from tui_gateway import server
    _child("c-launch", "default-conv", server._hermes_home)

    assert _subagents("bot2") == {} and opened == []
    assert _subagents() == {"default-conv": 1} and opened == ["launch"]

    # The profile's first child is reported by the very next call: nothing about the idle answer is remembered.
    _child("c-bot2", "bot2-conv", server._hermes_home / "profiles" / "bot2")
    assert _subagents("bot2") == {"bot2-conv": 1} and opened == ["launch", "bot2"]


def test_a_background_process_still_opens_every_profiles_store(two_profiles, opened):
    """A process names no home, so an idle-looking profile must still be asked whether the process is its own."""
    spawn, roster = two_profiles
    spawn("proc_bot2", parent="bot2-conv")

    assert roster("bot2") == {"bot2-conv": 1}
    assert opened == ["bot2"]


def test_a_profile_reached_through_a_link_still_reports_its_children(two_profiles, tmp_path, monkeypatch):
    import hermes_constants
    from tui_gateway import server
    profiles = server._hermes_home / "profiles"
    moved = tmp_path / "elsewhere" / "bot2"
    moved.parent.mkdir()
    (profiles / "bot2").rename(moved)
    try:
        (profiles / "bot2").symlink_to(moved, target_is_directory=True)
    except OSError:
        pytest.skip("no symlinks here")
    monkeypatch.setattr(hermes_constants, "_HOME_KEY_CACHE", {})  # a process that started with the link in place
    for n, home in enumerate((moved, profiles / "bot2")):  # stamped from either spelling of the home
        _child(f"c{n}", "bot2-conv", home)

    assert _subagents("bot2") == {"bot2-conv": 2}


def test_child_task_labels_never_cross_profiles_even_with_colliding_session_ids(two_profiles):
    """Two on-disk homes in one process with a colliding session id: real ``_register_child`` children
    stay fenced to their own profile (across real Persistence, db_path wrappers, explicit profile
    overrides, and unbound fail-closed children) over direct RPC, ``ws_legacy_fallback``, and the
    canonical ``AuthorityConnection`` -> fallback selection gate."""
    from agent.subagents import registry as reg
    from agent.subagents.child_run import _register_child
    from gateway.runtime_bootstrap import _PURPOSE_CAPABILITIES
    from gateway.session_controls import AuthorityConnection
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from persistence_assembly import open_persistence, profile_scope, store_home_key
    from tests.fixtures.storage_seed import seed_session
    from tui_gateway import server
    from tui_gateway.ws import _is_unknown_method
    from tui_gateway.ws_legacy_fallback import dispatch_legacy, legacy_fallback_allowed

    _spawn, _roster = two_profiles
    launch = server._hermes_home
    bot2 = launch / "profiles" / "bot2"

    # Seed an identical colliding session id in BOTH profiles' state.db files.
    launch_db = server._get_db()
    seed_session(launch_db, "shared-sid", "tui")
    with open_persistence(profile_scope(home=bot2)) as bot2_db:
        seed_session(bot2_db, "shared-sid", "tui")

    with server._profile_db({}) as db_launch:
        launch_key = store_home_key(db_launch)
    with server._profile_db({"profile": "bot2"}) as db_bot2:
        bot2_key = store_home_key(db_bot2)
    assert launch_key and bot2_key and launch_key != bot2_key

    # 1. Launch child backed by real Persistence handle.
    c_launch = SimpleNamespace(
        _subagent_id="c-launch", _delegate_depth=1, _parent_session_id="shared-sid", _session_db=launch_db,
    )
    _register_child(c_launch, None, "LAUNCH_SECRET_TASK", owner_session_id=None, owner_transport=None,
                    owner_session_record=None)
    reg._active_subagents["c-launch"]["started_at"] = 10.0

    # 2. Secondary child backed by a db_path-bearing store wrapper (non-Persistence path of store_home_key).
    c_bot2 = SimpleNamespace(
        _subagent_id="c-bot2", _delegate_depth=1, _parent_session_id="shared-sid",
        _session_db=SimpleNamespace(db_path=bot2 / "state.db"),
    )
    _register_child(c_bot2, None, "BOT2_SECRET_TASK", owner_session_id=None, owner_transport=None,
                    owner_session_record=None)
    reg._active_subagents["c-bot2"]["started_at"] = 20.0

    # 3. Secondary child with no store, bound only via explicit context-local override.
    token = set_hermes_home_override(str(bot2))
    try:
        c_bot2_override = SimpleNamespace(
            _subagent_id="c-bot2-ov", _delegate_depth=1, _parent_session_id="bot2-conv", _session_db=None,
        )
        _register_child(c_bot2_override, None, "BOT2_OVERRIDE_TASK", owner_session_id=None, owner_transport=None,
                        owner_session_record=None)
        reg._active_subagents["c-bot2-ov"]["started_at"] = 30.0
    finally:
        reset_hermes_home_override(token)

    # 4. Unbound child on the colliding id with no store and no override: omitted by BOTH profiles.
    c_unbound = SimpleNamespace(
        _subagent_id="c-unbound", _delegate_depth=1, _parent_session_id="shared-sid", _session_db=None,
    )
    _register_child(c_unbound, None, "UNBOUND_SECRET_TASK", owner_session_id=None, owner_transport=None,
                    owner_session_record=None)
    assert reg._active_subagents["c-unbound"]["owner_profile_home"] is None

    def direct(profile=None):
        params = {"profile": profile} if profile else {}
        return server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "subagent.roster", "params": params})

    def via_socket_fallback(profile_home):
        req = {"jsonrpc": "2.0", "id": 1, "method": "subagent.roster", "params": {}}
        auth_conn = AuthorityConnection(
            SimpleNamespace(profile_id=str(profile_home), instance_id="inst-1", sessions={}, events={}, runner=None),
            SimpleNamespace(write=lambda _frame: True),
            {"user_id": "owner", "provider": "local", "profile_id": str(profile_home), "instance_id": "inst-1",
             "capabilities": list(_PURPOSE_CAPABILITIES["interactive"])},
        )
        canon_resp = asyncio.run(auth_conn.dispatch(req))
        assert _is_unknown_method(canon_resp)
        assert "subagent.roster" in server._methods
        assert legacy_fallback_allowed(auth_conn.actor, "subagent.roster")

        written, done = [], threading.Event()
        transport = types.SimpleNamespace(write=lambda frame: written.append(frame) or done.set() or True)
        reply = dispatch_legacy(server, req, transport, auth_conn.actor)
        if reply is not None:
            return reply
        assert done.wait(10), "subagent.roster timed out on legacy fallback"
        return written[0]

    for label, resp in (("direct-launch", direct()), ("fallback-launch", via_socket_fallback(launch))):
        wire = json.dumps(resp)
        assert "BOT2_SECRET_TASK" not in wire and "BOT2_OVERRIDE_TASK" not in wire, label
        assert "UNBOUND_SECRET_TASK" not in wire and "c-unbound" not in wire, label
        assert "c-bot2" not in wire and "bot2-conv" not in wire, label
        sessions = {e["session_id"]: e for e in resp["result"]["sessions"]}
        assert list(sessions) == ["shared-sid"], label
        assert sessions["shared-sid"]["subagents"] == 1, label
        assert sessions["shared-sid"]["tasks"] == [
            {"subagent_id": "c-launch", "goal": "LAUNCH_SECRET_TASK", "status": "running", "started_at": 10.0},
        ], label

    for label, resp in (("direct-bot2", direct("bot2")), ("fallback-bot2", via_socket_fallback(bot2))):
        wire = json.dumps(resp)
        assert "LAUNCH_SECRET_TASK" not in wire and "c-launch" not in wire and "default-conv" not in wire, label
        assert "UNBOUND_SECRET_TASK" not in wire and "c-unbound" not in wire, label
        sessions = {e["session_id"]: e for e in resp["result"]["sessions"]}
        assert set(sessions) == {"shared-sid", "bot2-conv"}, label
        assert sessions["shared-sid"]["subagents"] == 1, label
        assert sessions["shared-sid"]["tasks"] == [
            {"subagent_id": "c-bot2", "goal": "BOT2_SECRET_TASK", "status": "running", "started_at": 20.0},
        ], label
        assert sessions["bot2-conv"]["tasks"] == [
            {"subagent_id": "c-bot2-ov", "goal": "BOT2_OVERRIDE_TASK", "status": "running", "started_at": 30.0},
        ], label


def test_a_chat_waiting_on_its_loop_is_listed_by_its_own_profile_only(two_profiles, opened):
    """Desktop marks these rows, so a loop nothing will fire again must not be listed: a classic CLI that quit
    ends its chat and leaves the route-less loop active, while a routed loop fires in an ended chat too."""
    from hermes_cli.loops import LoopState
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session
    from tui_gateway import server
    route = {"platform": "local", "chat_id": "c"}
    with open_persistence(profile_scope(home=server._hermes_home / "profiles" / "bot2")) as db:
        for sid, state, ended in (
            ("cli-open", LoopState(prompt="p"), False), ("cli-quit", LoopState(prompt="p"), True),
            ("routed", LoopState(prompt="p", route=route), True),
            ("paused", LoopState(prompt="p", status="paused", route=route), False),
        ):
            seed_session(db, sid, "cli")
            db.state_meta.set(f"loop:{sid}", state.to_json())
            if ended:
                db.sessions.end(sid, "cli_close")

    def loops(profile=None):
        resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "subagent.roster",
                                      "params": {"profile": profile} if profile else {}})
        assert not any(e["subagents"] or e["background"] for e in resp["result"]["sessions"])
        return {e["session_id"] for e in resp["result"]["sessions"] if e["loop"]}

    assert loops("bot2") == {"cli-open", "routed"}
    assert loops() == set()


def test_a_roster_that_could_not_read_the_loops_says_so(two_profiles, opened, monkeypatch):
    """Desktop ends a waiting loop's mark when a roster omits it, so a failed read must not look like "none"."""
    from gateway import run_idle_gates
    from tui_gateway import server

    def known():
        return server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "subagent.roster",
                                      "params": {"profile": "bot2"}})["result"]["loops"]

    with monkeypatch.context() as patched:
        patched.setattr(run_idle_gates, "_profile_session_db_probe", lambda _home: None)
        assert known() is False
    assert known() is True
