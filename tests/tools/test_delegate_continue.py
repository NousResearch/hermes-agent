"""delegate_task(action="continue"): a finished child the conversation owns runs again on its own conversation.

The child is rebuilt on the route and toolsets it ran with, its history comes from its saved transcript, and the
follow-up message is its next turn, dispatched as a new background unit through the normal async delegation path.
Only the model is scripted: registry, child build, store, dispatch and completion delivery are the real ones.
"""

import json
import sqlite3
import subprocess
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import hermes_yaml as yaml
import pytest

from agent.child_identity import bind_child_identity
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import conversation, session_row
from tests.fixtures.storage_seed import seed_session
from tests.waiting import wait_until
from terminal_backends.process_registry import process_registry


@pytest.fixture(autouse=True)
def _empty_completion_queue():
    def drain():
        while not process_registry.completion_queue.empty():
            process_registry.completion_queue.get_nowait()
    drain()
    yield
    drain()


class _ScriptedModel:
    """Stands in for AIAgent: records how each child was built and what each turn saw, and persists each turn
    into the child's dedicated store handle the way a real child's transcript lands there."""

    def __init__(self):
        self.builds, self.turns = [], []

    def __call__(self, **kw):
        from hermes_constants import get_hermes_home
        from tools.terminal_tool import get_session_cwd

        child = MagicMock(_delegate_continue_history=None, _session_init_model_config={})
        child.session_id = kw.get("session_id") or f"child-sess-{len(self.builds)}"
        child.model, child.provider = kw.get("model"), kw.get("provider")
        child._parent_session_id = kw.get("parent_session_id")  # the ownership spine, as AIAgent stamps it
        child.get_activity_summary.return_value = {"api_call_count": 1, "current_tool": None, "last_activity_ts": 0}
        db = child._session_db = kw["session_db"]
        bind_child_identity(child, kw.get("child_identity"))  # as AIAgent's construction binds it

        def run_conversation(user_message, conversation_history=None, **_):
            from tests.fixtures.storage_seed import seed_messages, seed_session
            self.turns.append({"session_id": child.session_id, "message": user_message,
                               "cwd": get_session_cwd(child._subagent_id),
                               "history": conversation_history, "home": str(get_hermes_home())})
            seed_session(db, child.session_id, "subagent", parent_session_id=kw.get("parent_session_id"))
            reply = f"done: {user_message}"
            seed_messages(db, child.session_id, {"role": "user", "content": user_message},
                          {"role": "assistant", "content": reply})
            return {"final_response": reply, "completed": True, "api_calls": 1}

        child.run_conversation.side_effect = run_conversation
        self.builds.append({**kw, "home": str(get_hermes_home())})
        return child


def _parent(session_id="parent-sess", db=None):
    parent = MagicMock()
    parent.base_url, parent.api_key, parent.provider = "https://openrouter.ai/api/v1", "parent-key", "openrouter"
    parent.api_mode, parent.model, parent.platform = "chat_completions", "parent-model", "cli"
    parent.providers_allowed = parent.providers_ignored = parent.providers_order = parent.provider_sort = None
    parent.session_id, parent._delegate_depth, parent._interrupt_requested = session_id, 0, False
    parent.enabled_toolsets, parent.disabled_toolsets = ["terminal", "file", "web"], []
    # One storage handle as the store and its interface: the children's stores open its scope, and the
    # compression-lineage ownership check reads through it.
    parent._session_db = parent.persistence = db if db is not None else open_persistence(profile_scope())
    seed_session(parent.persistence, session_id, "cli")
    parent._active_children, parent._active_children_lock = [], threading.Lock()
    parent._print_fn = parent.tool_progress_callback = parent.thinking_callback = None
    return parent


def _completion(delegation_id):
    """The async_delegation completion event for one dispatched unit."""
    def find():
        while not process_registry.completion_queue.empty():
            evt = process_registry.completion_queue.get_nowait()
            if evt.get("type") == "async_delegation" and evt.get("delegation_id") == delegation_id:
                return evt
        return None
    return wait_until(find, what=f"completion of {delegation_id}")


def _spawn(parent, goal):
    from agent.subagents.spawn import delegate_task
    out = json.loads(delegate_task(tasks=[{"goal": goal, "context": "repo at /src"}], background=True,
                                   parent_agent=parent))
    assert out["status"] == "dispatched", out
    _completion(out["delegation_id"])
    return out["subagent_ids"][0], out["delegation_id"]


@pytest.fixture
def twin_parents(tmp_path):
    """Two conversations of two profiles that share one session id, as a restored store leaves them."""
    homes = [tmp_path / "profiles" / name for name in ("alpha", "beta")]
    for home in homes:
        home.mkdir(parents=True)
    with open_persistence(profile_scope(home=homes[0])) as alpha, open_persistence(profile_scope(home=homes[1])) as beta:
        yield _parent("shared-sess", alpha), _parent("shared-sess", beta)


def test_only_its_own_profile_can_continue_a_finished_child(twin_parents):
    from agent.subagents.spawn import delegate_task

    alpha, beta = twin_parents
    model = _ScriptedModel()
    with patch("run_agent.AIAgent", side_effect=model):
        sid, _ = _spawn(alpha, "write the parser")
        refused = json.loads(delegate_task(action="continue", subagent_id=sid, message="more", parent_agent=beta))
        assert "No finished subagent" in refused["error"]
        assert len(model.turns) == 1

        delegate_task(action="continue", subagent_id=sid, message="more", parent_agent=alpha)
    assert [turn["message"] for turn in model.turns][1:] == ["more"]


def test_only_its_own_profile_sees_and_controls_a_running_child(twin_parents):
    from agent.subagents.child_run import _register_child
    from agent.subagents.registry import _unregister_subagent
    from agent.subagents.spawn import delegate_task

    alpha, beta = twin_parents
    child = MagicMock(_subagent_id="sa-twin", _parent_session_id="shared-sess", _delegate_depth=1,
                      _delegate_parent_ref=None, _session_db=alpha._session_db, _live_transcript_path=None)
    child.steer.return_value = True
    _register_child(child, alpha, "alpha's task", owner_session_id=None, owner_transport=None, owner_session_record=None)
    try:
        assert json.loads(delegate_task(action="list", parent_agent=beta))["count"] == 0
        for action in ("steer", "stop"):
            out = json.loads(delegate_task(action=action, subagent_id="sa-twin", message="turn left", parent_agent=beta))
            assert "No live subagent" in out["error"]
        child.steer.assert_not_called()
        child.hard_interrupt.assert_not_called()

        assert json.loads(delegate_task(action="list", parent_agent=alpha))["count"] == 1
        out = json.loads(delegate_task(action="steer", subagent_id="sa-twin", message="turn left", parent_agent=alpha))
        assert out["status"] == "queued"
    finally:
        _unregister_subagent("sa-twin")


def test_continue_runs_the_finished_child_on_its_transcript_route_and_toolsets():
    from agent.subagents.spawn import delegate_task

    model = _ScriptedModel()
    parent = _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        sid, first_id = _spawn(parent, "write the parser")
        parent.model = "switched-model"  # the parent moved on; the child keeps its own route
        out = json.loads(delegate_task(action="continue", subagent_id=sid, message="now add tests for it",
                                       background=True, parent_agent=parent))
        assert out.get("status") == "dispatched", out
        assert out["subagent_ids"] == [sid] and out["delegation_id"] != first_id
        done = _completion(out["delegation_id"])

    first, again = model.builds
    assert again["session_id"] == model.turns[0]["session_id"]  # same conversation, not a new session
    for key in ("model", "provider", "base_url", "enabled_toolsets", "ephemeral_system_prompt"):
        assert again[key] == first[key], key
    assert first["model"] == "parent-model"
    turn = model.turns[1]
    assert turn["message"] == "now add tests for it"
    assert [(m["role"], m["content"]) for m in turn["history"]] == [
        # The first turn is main's brief (context first, a cacheable prefix); the follow-up goes out bare.
        ("user", "CONTEXT:\nrepo at /src\n\nTASK:\nwrite the parser"),
        ("assistant", "done: CONTEXT:\nrepo at /src\n\nTASK:\nwrite the parser")]
    assert "done: now add tests for it" in json.dumps(done)
    stored = conversation(parent.persistence, turn["session_id"])
    assert [m["content"] for m in stored][-2:] == ["now add tests for it", "done: now add tests for it"]


@pytest.mark.parametrize("site", ["agent", "registry"])
@pytest.mark.parametrize("named", [
    {"model": "other-model"},
    {"provider": "other-provider"},
    {"model": {"id": "other-model"}},
    {"tasks": [{"goal": "now add tests for it", "model": "other-model"}]},
    {"tasks": json.dumps([{"goal": "now add tests for it", "provider": "other-provider"}])},
], ids=["model", "provider", "malformed", "task", "json-string-task"])
def test_a_continue_naming_a_route_starts_nothing_and_leaves_the_child_continuable(site, named):
    """A continued child keeps the route it ran on, so a ``model``/``provider`` on the call is refused before the
    child is claimed: it never runs on another model than the one named, and the corrected resend runs it. Blank
    values name nothing."""
    from run_agent import AIAgent
    from tools.registry import registry
    import tools.delegate_task_tool  # registers delegate_task

    model, parent = _ScriptedModel(), _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        sid, _ = _spawn(parent, "write the parser")

        def send(**extra):
            args = {"action": "continue", "subagent_id": sid, "message": "now add tests for it", **extra}
            if site == "agent":
                return json.loads(AIAgent._dispatch_delegate_task(parent, args))
            return json.loads(registry.get_entry("delegate_task").handler(args, parent_agent=parent))

        refused = send(**named)
        if "delegation_id" in refused:  # let a wrongly started child finish before the test fails
            _completion(refused["delegation_id"])
        assert "error" in refused and len(model.builds) == 1, refused
        assert "without" in refused["error"] and "other-" not in refused["error"]
        out = send(model="", provider=None)
        assert out.get("status") == "dispatched", out
        _completion(out["delegation_id"])
    assert [t["message"] for t in model.turns][1:] == ["now add tests for it"]


def test_continue_after_the_parent_rotated_keeps_the_child_marked_as_its_parents_delegate():
    """Regression for #162922. The retired ``compression.in_place: false`` moved the chat to a new session id.
    A continue after that rebuilt the child with the chat's NEW id as its ``_delegate_from`` while the row kept its
    original parent, so every reader that matches marker to parent took the child for the chat's continuation."""
    from agent.subagents.spawn import delegate_task
    from persistence.conversation.sessions import END_REASON_COMPRESSION

    class _ConfigWritingModel(_ScriptedModel):
        """Also merges the constructor config into the child's row each turn, as ``AIAgent._ensure_db_session`` does."""

        def __call__(self, **kw):
            child = super().__call__(**kw)
            run_turn = child.run_conversation.side_effect

            def run_and_persist_config(*args, **kwargs):
                result = run_turn(*args, **kwargs)
                kw["session_db"].sessions.patch_model_config(child.session_id, child._session_init_model_config)
                return result
            child.run_conversation.side_effect = run_and_persist_config
            return child

    model = _ConfigWritingModel()
    parent = _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        sid, _ = _spawn(parent, "write the parser")
        parent.persistence.sessions.end(parent.session_id, END_REASON_COMPRESSION)
        parent.session_id = seed_session(parent.persistence, "parent-sess-2", "cli", parent_session_id="parent-sess")
        out = json.loads(delegate_task(action="continue", subagent_id=sid, message="now add tests for it",
                                       background=True, parent_agent=parent))
        assert out.get("status") == "dispatched", out
        _completion(out["delegation_id"])

    child_row = parent.persistence.sessions.get(model.turns[1]["session_id"])
    assert child_row.model_config["_delegate_from"] == child_row.parent_session_id == "parent-sess"


def test_an_inherited_route_refuses_once_the_parent_switched_provider():
    from agent.subagents.spawn import delegate_task
    from agent.subagents.registry import _recent_subagents

    model = _ScriptedModel()
    parent = _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        sid, _ = _spawn(parent, "write the parser")
        parent.provider, parent.base_url = "custom", "https://second.invalid/v1"
        out = json.loads(delegate_task(action="continue", subagent_id=sid, message="more", background=True,
                                       parent_agent=parent))
        assert "openrouter" in out["error"] and "Spawn a new task" in out["error"], out
        assert len(model.builds) == 1 and "resume" in _recent_subagents[sid]  # nothing built, nothing consumed

        parent.provider, parent.base_url = "openrouter", "https://openrouter.ai/api/v1"
        out = json.loads(delegate_task(action="continue", subagent_id=sid, message="more", background=True,
                                       parent_agent=parent))
        assert out.get("status") == "dispatched", out
        _completion(out["delegation_id"])
    assert (model.builds[1]["provider"], model.builds[1]["base_url"]) == ("openrouter", "https://openrouter.ai/api/v1")


def test_a_continue_refused_at_admission_can_be_continued_again():
    from agent.subagents.spawn import delegate_task
    from agent.subagents.registry import _recent_subagents

    model = _ScriptedModel()
    parent = _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        sid, _ = _spawn(parent, "write the parser")
        with patch("agent.subagents.background._persist_dispatch", side_effect=OSError("disk full")):
            out = json.loads(delegate_task(action="continue", subagent_id=sid, message="more", background=True,
                                           parent_agent=parent))
        assert out.get("reason") == "admission_failed", out
        assert len(model.turns) == 1 and "resume" in _recent_subagents[sid]  # never ran, nothing consumed

        out = json.loads(delegate_task(action="continue", subagent_id=sid, message="more", background=True,
                                       parent_agent=parent))
        assert out.get("status") == "dispatched", out
        _completion(out["delegation_id"])
    assert [turn["message"] for turn in model.turns][1:] == ["more"]

def test_continue_on_a_running_child_points_to_steer():
    from agent.subagents.spawn import _register_subagent, _unregister_subagent, delegate_task

    parent = _parent()
    _register_subagent({"subagent_id": "sa-cont-live", "goal": "g", "agent": MagicMock(),
                        "owner_agent_session_id": parent.session_id})
    try:
        out = json.loads(delegate_task(action="continue", subagent_id="sa-cont-live", message="more",
                                       parent_agent=parent))
    finally:
        _unregister_subagent("sa-cont-live")
    assert "still running" in out["error"] and "steer" in out["error"]


def _finished(sid, owner):
    """A finished delegate_task child as the registry retains it."""
    from agent.subagents.spawn import _register_subagent, _unregister_subagent
    from agent.subagents.routes import TaskRoute

    child = MagicMock()
    child.session_id = f"{sid}-session"
    child._delegate_resume = {"goal": "g", "context": None, "toolsets": ["file"], "route": TaskRoute({}, {})}
    _register_subagent({"subagent_id": sid, "goal": "g", "agent": child, "owner_agent_session_id": owner})
    _unregister_subagent(sid, agent=child)


def test_non_owner_unknown_and_evicted_ids_are_not_found():
    from agent.subagents.spawn import delegate_task
    from agent.subagents.registry import _RECENT_SUBAGENTS_CAP, _recent_subagents

    parent = _parent()
    _finished("sa-cont-foreign", owner="someone-else")
    _finished("sa-cont-evicted", owner=parent.session_id)
    assert "resume" in _recent_subagents["sa-cont-evicted"]
    for i in range(_RECENT_SUBAGENTS_CAP):
        _finished(f"sa-cont-filler-{i}", owner="filler")

    for sid in ("sa-cont-foreign", "sa-cont-unknown", "sa-cont-evicted"):
        out = json.loads(delegate_task(action="continue", subagent_id=sid, message="more", parent_agent=parent))
        assert "No finished subagent" in out["error"], sid


def test_one_shot_sessions_are_not_offered_continue():
    from tools.delegate_task_tool import DELEGATE_TASK_SCHEMA, _build_dynamic_schema_overrides, oneshot_delegate_function

    full = {**DELEGATE_TASK_SCHEMA, **_build_dynamic_schema_overrides()}
    assert "continue" in full["parameters"]["properties"]["action"]["enum"]
    oneshot = oneshot_delegate_function(full)
    assert "action" not in oneshot["parameters"]["properties"]
    assert "continue" not in json.dumps(oneshot["parameters"])


def test_one_shot_sessions_refuse_continue_without_consuming_it(monkeypatch):
    from agent.subagents.spawn import delegate_task
    from agent.subagents.registry import _recent_subagents

    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")  # the finite ``chat -q`` marker
    parent = _parent()
    _finished("sa-cont-oneshot", owner=parent.session_id)
    out = json.loads(delegate_task(action="continue", subagent_id="sa-cont-oneshot", message="more",
                                   parent_agent=parent))
    assert "one-shot" in out["error"], out
    assert "resume" in _recent_subagents["sa-cont-oneshot"]


def _write_profile(home, *, host, model, key):
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump({
        "model": {"provider": "custom", "base_url": f"https://{host}/v1", "default": model, "key_env": "PROFILE_KEY"},
    }), encoding="utf-8")
    (home / ".env").write_text(f"PROFILE_KEY={key}\n", encoding="utf-8")


@pytest.mark.live_system_guard_bypass  # its HOME is the test's own tmp dir: the "real" Hermes root is temporary
def test_profile_routed_child_continues_inside_its_profile_scope(tmp_path, monkeypatch):
    from agent.subagents.spawn import delegate_task
    from agent.subagents.routes import _route_to_task_route

    launch = tmp_path / "os-home" / ".hermes"
    coder = launch / "profiles" / "coder"
    _write_profile(launch, host="launch.invalid", model="launch-model", key="launch-key")
    _write_profile(coder, host="coder.invalid", model="coder-model", key="coder-key")
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("PROFILE_KEY", "launch-key")

    model = _ScriptedModel()
    parent = _parent(db=open_persistence(profile_scope(home=tmp_path / "parent-db")))
    route = _route_to_task_route({"profile": "coder", "label": "coder"}, parent, {})
    with patch("run_agent.AIAgent", side_effect=model), \
            patch("agent.subagents.routes.resolve_task_routes", return_value=([route], None)):
        sid, _ = _spawn(parent, "work as coder")
    with patch("run_agent.AIAgent", side_effect=model):  # continue never asks the backend again
        out = json.loads(delegate_task(action="continue", subagent_id=sid, message="and the follow-up",
                                       background=True, parent_agent=parent))
        assert out.get("status") == "dispatched", out
        _completion(out["delegation_id"])

    again = model.builds[1]
    assert again["home"] == str(coder) and model.turns[1]["home"] == str(coder)
    assert (again["model"], again["api_key"]) == ("coder-model", "coder-key")
    brief = "CONTEXT:\nrepo at /src\n\nTASK:\nwork as coder"
    assert [m["content"] for m in model.turns[1]["history"]] == [brief, f"done: {brief}"]


@pytest.mark.parametrize("background", [False, True], ids=["synchronous", "sync-fallback"])
def test_joined_result_handle_can_continue_the_same_child(background):
    from tools import delegate_task_tool  # register the real handler

    registry = delegate_task_tool.registry
    model, parent = _ScriptedModel(), _parent()
    with patch("run_agent.AIAgent", side_effect=model), \
            patch("agent.subagents.batch._resolve_async_wake_sid", return_value=None):
        out = json.loads(registry.dispatch("delegate_task", {"goal": "write parser", "background": background},
                                           parent_agent=parent))
        if background:
            assert "SYNCHRONOUSLY" in out["note"]
        sid = out["results"][0]["subagent_id"]
        again = json.loads(registry.dispatch("delegate_task", {
            "action": "continue", "subagent_id": sid, "message": "add tests", "background": False,
        }, parent_agent=parent))
    assert again["results"][0]["subagent_id"] == sid
    assert model.turns[1]["session_id"] == model.turns[0]["session_id"]
    assert model.turns[1]["history"][-1]["content"] == "done: write parser"


@pytest.mark.parametrize("caller", ["root", "rebuilt-root", "compressed-root"])
def test_finished_grandchild_keeps_ancestor_continuation_ownership(caller):
    from agent.subagents.spawn import delegate_task

    model, root = _ScriptedModel(), _parent("root-sess")
    middle = _parent("middle-sess", db=root._session_db)
    middle._delegate_parent_ref = weakref.ref(root)
    with patch("run_agent.AIAgent", side_effect=model):
        sid, _ = _spawn(middle, "grandchild work")
        foreign = _parent("unrelated-sess", db=root._session_db)
        refused = json.loads(delegate_task(action="continue", subagent_id=sid, message="foreign work",
                                            background=True, parent_agent=foreign))
        assert "not yours" in refused["error"]
        immediate = json.loads(delegate_task(action="continue", subagent_id=sid, message="immediate follow-up",
                                             background=True, parent_agent=middle))
        assert immediate.get("status") == "dispatched", immediate
        _completion(immediate["delegation_id"])
        parent = root
        if caller in {"rebuilt-root", "compressed-root"}:
            parent = _parent("root-sess", db=root._session_db)
        if caller == "compressed-root":
            seed_session(root.persistence, "root-rotated", "cli", parent_session_id="root-sess")
            root.persistence.sessions.end("root-sess", "compression")
            parent.session_id = "root-rotated"
        out = json.loads(delegate_task(action="continue", subagent_id=sid, message="more grandchild work",
                                       background=True, parent_agent=parent))
        assert out.get("status") == "dispatched", out
        _completion(out["delegation_id"])
    assert model.turns[2]["session_id"] == model.turns[0]["session_id"]


def test_spawner_keeps_ownership_after_root_continues_grandchild():
    from agent.subagents.spawn import delegate_task

    model, root = _ScriptedModel(), _parent("root-sess")
    middle = _parent("middle-sess", db=root._session_db)
    middle._delegate_parent_ref = weakref.ref(root)
    foreign = _parent("unrelated-sess", db=root._session_db)
    with patch("run_agent.AIAgent", side_effect=model):
        sid, _ = _spawn(middle, "grandchild work")
        out = json.loads(delegate_task(action="continue", subagent_id=sid, message="root follow-up",
                                       background=True, parent_agent=root))
        assert out.get("status") == "dispatched", out
        _completion(out["delegation_id"])
        refused = json.loads(delegate_task(action="continue", subagent_id=sid, message="foreign work",
                                           background=True, parent_agent=foreign))
        assert "not yours" in refused["error"], refused
        again = json.loads(delegate_task(action="continue", subagent_id=sid, message="middle follow-up",
                                         background=True, parent_agent=middle))
        assert again.get("status") == "dispatched", again
        _completion(again["delegation_id"])


def test_resume_claim_checks_ownership_without_lock_and_only_one_claim_wins(monkeypatch):
    from agent.subagents import registry
    from agent.subagents.continuation import _claim_resume

    parent, sid = _parent(), "sa-cont-claim-race"
    _finished(sid, owner=parent.session_id)
    spec = registry._recent_subagents[sid]["resume"]
    owns = registry._owns_subagent_record
    checked = threading.Barrier(2, timeout=10)

    def check_ownership(record, caller):
        acquired = registry._active_subagents_lock.acquire(blocking=False)
        assert acquired, "ownership lookup must leave the registry available"
        registry._active_subagents_lock.release()
        result = owns(record, caller)
        checked.wait()
        return result

    monkeypatch.setattr(registry, "_owns_subagent_record", check_ownership)
    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = [pool.submit(_claim_resume, sid, parent) for _ in range(2)]
        results = [claim.result(timeout=15) for claim in claims]
    assert sum(claimed is spec and error is None for claimed, error in results) == 1
    assert sum(claimed is None and "No finished subagent" in error for claimed, error in results) == 1


def test_resume_claim_refuses_a_record_replaced_during_ownership_check(monkeypatch):
    from agent.subagents import registry
    from agent.subagents.continuation import _claim_resume

    parent, sid = _parent(), "sa-cont-replaced"
    _finished(sid, owner=parent.session_id)
    record = registry._recent_subagents[sid]
    replacement = {**record, "resume": {**record["resume"]}}

    def replace_record(*_):
        monkeypatch.setitem(registry._recent_subagents, sid, replacement)
        return True

    monkeypatch.setattr(registry, "_owns_subagent_record", replace_record)
    spec, error = _claim_resume(sid, parent)
    assert spec is None and "No finished subagent" in error
    assert "resume" in record and "resume" in replacement


def test_timeout_continue_waits_for_worker_close_and_resource_cleanup(monkeypatch):
    from agent.subagents import spawn as delegate_tool

    parent, model = _parent(), _ScriptedModel()
    worker_release, close_release, cleanup_release, next_release = [threading.Event() for _ in range(4)]
    worker_started, close_started, close_done, cleanup_started, cleanup_done, next_started = [
        threading.Event() for _ in range(6)]
    resources = {}

    def build(**kw):
        child = model(**kw)
        original_run = child.run_conversation.side_effect
        first = len(model.builds) == 1

        def run(**args):
            if first:
                result = original_run(**args)
                worker_started.set()
                assert worker_release.wait(30)
                return result
            resources[child.session_id] = "continued task"
            next_started.set()
            assert next_release.wait(30)
            return original_run(**args)

        def close():
            if first:
                close_started.set()
                assert close_release.wait(30)
            parent.persistence.sessions.end(child.session_id, "completed")
            resources.pop(child.session_id, None)
            if first:
                close_done.set()

        child.run_conversation.side_effect, child.close.side_effect = run, close
        return child

    def shutdown_kernels(session_id):
        if close_done.is_set() and not next_started.is_set():
            cleanup_started.set()
            assert cleanup_release.wait(30)
            resources.pop(session_id, None)
            cleanup_done.set()

    # Force the existing inactivity-timeout path only after the worker reaches its barrier.
    def timeout_first(run, settled, timeout):
        if len(model.builds) == 1:
            assert worker_started.wait(10)
            raise TimeoutError()
        assert settled.wait(30)

    monkeypatch.setattr("agent.subagents.child_run._ChildRun.wait_liveness_aware", timeout_first)
    monkeypatch.setattr("agent.subagents.child_run._get_child_timeout", lambda: 1)
    monkeypatch.setattr("tools.code_kernel.shutdown_kernels_for_delegated_child", shutdown_kernels)

    def follow_up(sid):
        return json.loads(delegate_tool.delegate_task(action="continue", subagent_id=sid, message="follow up",
                                                      background=True, parent_agent=parent))

    attempted = None
    with patch("run_agent.AIAgent", side_effect=build):
        try:
            sid, _ = _spawn(parent, "timed out work")
            attempted = follow_up(sid)
            assert "still stopping" in attempted.get("error", ""), attempted
            assert "Try again shortly; if this persists, spawn a new task." in attempted["error"]
            assert len(model.builds) == 1
            worker_release.set()
            assert close_started.wait(10)
            assert "still stopping" in follow_up(sid)["error"]
            close_release.set()
            assert cleanup_started.wait(10)
            assert "still stopping" in follow_up(sid)["error"]
            cleanup_release.set()
            assert cleanup_done.wait(10)

            def continue_when_ready():
                out = follow_up(sid)
                if "error" in out:
                    assert "still stopping" in out["error"], out
                    return None
                return out

            attempted = wait_until(continue_when_ready, what="resumable after complete old cleanup")
            assert attempted["subagent_ids"] == [sid]
            assert next_started.wait(10)
            session_id = model.turns[0]["session_id"]
            assert session_row(parent.persistence, session_id)["ended_at"] is None
            assert resources[session_id] == "continued task"
        finally:
            for event in (worker_release, close_release, cleanup_release, next_release):
                event.set()
            assert close_done.wait(10)
            if attempted and attempted.get("status") == "dispatched":
                _completion(attempted["delegation_id"])


@pytest.mark.parametrize("retained", ["both", "record", "memory"])
@pytest.mark.parametrize("finished", [False, True], ids=["unfinished", "finished"])
def test_a_child_at_its_iteration_limit_still_owes_its_structured_answer(finished, retained):
    """A child stopped by its iteration limit was continued without its ``output_schema``: prose came back with no
    ``schema_valid`` and no correction turn. The limit's own summary gets that correction too, on the first run and on
    a continue. A finished child already gave that answer; its follow-up is a new request. *retained*: what survived
    of the first run, its durable record (a restart), its in-process spec (the record expired) or both."""
    from agent.subagents.registry import _recent_subagents
    from agent.subagents.spawn import delegate_task
    from hermes_constants import get_hermes_home

    schema = {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]}
    if retained == "record":
        schema = {}  # An empty schema still requires syntactically valid JSON.
    replies = iter([('{"count": 1}', True), ("three of them", True)] if finished else [
        ("still counting", False), ('{"count": 1}', True), ("three of them", False), ('{"count": 3}', True)])
    model = _ScriptedModel()

    def build(**kw):
        child = model(**kw)
        run_turn = child.run_conversation.side_effect

        def run_conversation(user_message, **rest):
            text, completed = next(replies)
            return {**run_turn(user_message, **rest), "final_response": text, "completed": completed,
                    "turn_exit_reason": "text_response" if completed else "max_iterations_reached(1/1)"}
        child.run_conversation.side_effect = run_conversation
        return child

    parent = _parent()
    with patch("run_agent.AIAgent", side_effect=build):
        out = json.loads(delegate_task(tasks=[{"goal": "count the files", "output_schema": schema}], background=True,
                                       parent_agent=parent))
        first = _completion(out["delegation_id"])["results"][0]
        assert first["schema_valid"] is True and json.loads(first["summary"]) == {"count": 1}
        assert first["exit_reason"] == ("completed" if finished else "max_iterations")
        sid = out["subagent_ids"][0]
        wait_until(lambda: _recent_subagents[sid]["state"] == "resumable", what="the first run to settle")
        if retained == "record":
            _recent_subagents.clear()
        elif retained == "memory":
            with sqlite3.connect(get_hermes_home() / "state.db") as db:
                assert db.execute("DELETE FROM resumable_subagents WHERE subagent_id = ?", (sid,)).rowcount == 1
        out = json.loads(delegate_task(action="continue", subagent_id=sid, message="go on", background=True,
                                       parent_agent=parent))
        entry = _completion(out["delegation_id"])["results"][0]

    if finished:
        assert entry["summary"] == "three of them" and "schema_valid" not in entry and len(model.turns) == 2
    else:
        assert entry["schema_valid"] is True and json.loads(entry["summary"]) == {"count": 3}
        assert "OUTPUT CONTRACT" in model.turns[3]["message"] and len(model.turns) == 4


@pytest.mark.parametrize("blocked", [False, True])
def test_schema_retry_preserves_partial_answer_or_explicit_stop(blocked):
    from types import SimpleNamespace

    from agent.subagents.child_run import _validate_child_output_schema

    def retry(**kwargs):
        assert not blocked, "a BLOCKED report must not trigger a correction"
        return {"failed": True, "completed": False, "final_response": "Usage limit reached", "api_calls": 1}

    child = SimpleNamespace(_delegate_output_schema={}, run_conversation=retry)
    text = "BLOCKED: could not confirm the last write" if blocked else "Found three matching files"
    result = {"final_response": text, "api_calls": 1}
    outcome = _validate_child_output_schema(child, result, 0, "task", None)
    assert result["final_response"] == text
    assert outcome.valid is False and outcome.errors
    assert outcome.retries == (0 if blocked else 1)
    assert result["api_calls"] == 1 + outcome.retries


@pytest.fixture
def full_pool(monkeypatch):
    """One background slot, held by another chat's unit until the returned event is set."""
    from agent.subagents import background

    release = threading.Event()
    monkeypatch.setattr("agent.subagents.batch._get_max_async_children", lambda: 1)

    def occupy():
        held = background.dispatch_async_delegation(
            goal="hold the only slot", context=None, toolsets=None, role="leaf", model="m", session_key="other-chat",
            runner=lambda: release.wait(60) and {"status": "completed", "summary": "x"}, max_async_children=1)
        assert held["status"] == "dispatched", held
        return release
    yield occupy
    release.set()


def test_a_full_pool_queues_spawns_and_continues_outside_the_turn(full_pool):
    """Every call returns while the slot is taken; the calls then run one by one, oldest first, and report once.
    One stopped while it waits never starts and reports at once."""
    from agent.subagents.spawn import delegate_task

    model, parent = _ScriptedModel(), _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        sid, _ = _spawn(parent, "warm up")
        release = full_pool()

        def call(**kw):
            out = json.loads(delegate_task(background=True, parent_agent=parent, **kw))
            assert out["status"] == "dispatched" and out["queued"] is True, out
            return out
        stopped = call(tasks=[{"goal": "never"}])
        follow_up = call(action="continue", subagent_id=sid, message="follow up")
        spawned = call(tasks=[{"goal": "last"}])
        listed = json.loads(delegate_task(action="list", parent_agent=parent))["subagents"]
        assert [(e["status"], e["running_seconds"]) for e in listed] == [("queued", None)] * 3

        delegate_task(action="stop", subagent_id=stopped["subagent_ids"][0], parent_agent=parent)
        never_ran = _completion(stopped["delegation_id"])
        assert never_ran["results"][0]["not_started"] is True and never_ran["total_duration_seconds"] == 0
        assert len(model.turns) == 1, "nothing may start while the slot is taken"

        release.set()
        finished = {}  # a call may publish before the one it waited for: keep every event

        def both_reported():
            while not process_registry.completion_queue.empty():
                evt = process_registry.completion_queue.get_nowait()
                finished[evt.get("delegation_id")] = evt
            return {follow_up["delegation_id"], spawned["delegation_id"]} <= finished.keys()
        wait_until(both_reported, what="both waiting calls to report")
        assert [finished[call["delegation_id"]]["results"][0]["status"] for call in (follow_up, spawned)] == ["completed"] * 2
    assert [turn["message"].splitlines()[-1] for turn in model.turns[1:]] == ["follow up", "last"]


@pytest.mark.parametrize("isolated", [False, True])
def test_a_queued_child_works_where_its_parent_delegated(full_pool, tmp_path, monkeypatch, isolated):
    """The parent moves to another project, commits in the first one and starts a new turn while the call waits."""
    from agent.subagents.spawn import delegate_task
    from agent.subagents import worktree
    from tools.terminal_tool import record_session_cwd

    def git(repo, *args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, check=True,
                              capture_output=True, text=True).stdout.strip()

    create, trees = worktree.create_subagent_worktree, []

    def created(*args, **kw):
        trees.append((info := create(*args, **kw)) and (info["repo_root"], git(info["path"], "rev-parse", "HEAD")))
        return info
    monkeypatch.setattr(worktree, "create_subagent_worktree", created)
    monkeypatch.setattr("agent.subagents.child_run._get_worktree_isolation", lambda: isolated)
    first, second = tmp_path / "A", tmp_path / "B"
    for repo in (first, second):
        repo.mkdir()
        git(repo, "init", "-q")
        git(repo, "commit", "-q", "--allow-empty", "-m", repo.name)
    delegated_at = git(first, "rev-parse", "HEAD")

    model, parent = _ScriptedModel(), _parent()
    parent._current_task_id = "turn-1"
    record_session_cwd("turn-1", str(first))
    with patch("run_agent.AIAgent", side_effect=model):
        release = full_pool()
        out = json.loads(delegate_task(tasks=[{"goal": "fix it here"}], background=True, parent_agent=parent))
        assert out.get("queued") is True, out
        git(first, "commit", "-q", "--allow-empty", "-m", "later work")
        parent._current_task_id = "turn-2"
        for turn in ("turn-1", "turn-2"):
            record_session_cwd(turn, str(second))
        release.set()
        result = _completion(out["delegation_id"])["results"][0]
    assert result["status"] == "completed"
    assert trees == ([(str(first), delegated_at)] if isolated else [])
    assert isolated or model.turns[0]["cwd"] == str(first)


def test_a_continue_past_the_waiting_limit_is_refused_and_stays_continuable(full_pool):
    from agent.subagents.background import interrupt_for_session
    from agent.subagents.spawn import delegate_task

    model, parent = _ScriptedModel(), _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        sid, _ = _spawn(parent, "warm up")
        release = full_pool()
        for _ in range(40):  # a model that never stops asking
            out = json.loads(delegate_task(tasks=[{"goal": "pile up"}], background=True, parent_agent=parent))
            if out.get("status") != "dispatched":
                break
        assert out.get("reason") == "queue_full" and len(model.turns) == 1, "the pile must end in a refusal, never a run"

        def follow_up():
            return json.loads(delegate_task(action="continue", subagent_id=sid, message="follow up", background=True,
                                            parent_agent=parent))
        refused = follow_up()
        assert (refused["status"], refused["reason"]) == ("rejected", "queue_full")
        assert len(model.turns) == 1, "a refused continue must not run inline"
        interrupt_for_session(parent_session_id=parent.session_id)
        release.set()
        from agent.subagents.background import active_count
        wait_until(lambda: active_count() == 0, what="the slot to free")
        _completion(follow_up()["delegation_id"])
    assert len(model.turns) == 2
