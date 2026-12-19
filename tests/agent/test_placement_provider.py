"""Focused tests for PlacementProvider seam, schema merge, pinning, and lifecycle."""

from __future__ import annotations

import concurrent.futures
import json
from types import SimpleNamespace
from typing import Any, Mapping, Optional

import pytest

from agent.delegation_provider import DelegationProvider
from agent import delegation_registry, placement_registry
from agent.placement_provider import (
    PlacementError,
    PlacementHandle,
    PlacementPlan,
    PlacementProvider,
    list_sanitized_ssh_machines,
)
from agent.subagents import placement as sub_placement
from agent.subagents.child_run import _ChildRun, _signal_child_stop
from agent.subagents.continuation import continue_subagent
from agent.subagents.routes import TaskRoute, resolve_task_routes


class _DummyPlacementProvider(PlacementProvider):
    def __init__(
        self,
        name: str = "remote-workers",
        *,
        rev: int = 1,
        params: Optional[dict[str, dict[str, Any]]] = None,
        desc: str = "",
        available: bool = True,
        plan_fn=None,
        acquire_fn=None,
    ) -> None:
        self._name = name
        self._rev = rev
        self._params = params or {}
        self._desc = desc
        self._available = available
        self._plan_fn = plan_fn
        self._acquire_fn = acquire_fn

    @property
    def name(self) -> str:
        return self._name

    @property
    def rule_revision(self) -> int:
        return self._rev

    def is_available(self) -> bool:
        return self._available

    def task_parameters(self, config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        return dict(self._params)

    def description(self, config: Mapping[str, Any]) -> str:
        return self._desc

    def plan_task(self, task: Mapping[str, Any], config: Mapping[str, Any]) -> Optional[PlacementPlan]:
        if self._plan_fn is not None:
            return self._plan_fn(task, config)
        return None

    def acquire(self, plan: PlacementPlan, child_task_id: str, session_id: Optional[str]) -> PlacementHandle:
        if self._acquire_fn is not None:
            return self._acquire_fn(plan, child_task_id, session_id)
        raise PlacementError("not implemented", code="NOT_IMPLEMENTED")


class _DummyDelegationProvider(DelegationProvider):
    def __init__(self, name: str = "opts", params: Optional[dict[str, dict[str, Any]]] = None) -> None:
        self._name = name
        self._params = params or {}

    @property
    def name(self) -> str:
        return self._name

    def task_parameters(self, config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        return dict(self._params)

    def route_task(self, task: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
        return {}


@pytest.fixture(autouse=True)
def _clean_placement_state():
    placement_registry._reset_for_tests()
    sub_placement._reset_placed_state_for_tests()
    yield
    placement_registry._reset_for_tests()
    sub_placement._reset_placed_state_for_tests()


def test_list_sanitized_ssh_machines_strips_secrets_and_network_info(monkeypatch):
    from tools.user_device import machines as ud_machines

    monkeypatch.setattr(
        ud_machines,
        "list_agent_machines",
        lambda: (
            {
                "id": "mac-studio",
                "label": "Mac Studio",
                "host": "203.0.113.50",
                "user": "alice",
                "port": 2222,
                "key_path": "/home/alice/.ssh/id_ed25519",
                "token": "secret-tok",
            },
        ),
    )
    rows = list_sanitized_ssh_machines()
    assert rows == ({"id": "mac-studio", "label": "Mac Studio", "kind": "ssh"},)


def test_plugin_registrar_host_isolation_and_registry_selection():
    from hermes_cli.plugin_isolation import HOST_OBJECT_BASES, HOST_UNSUPPORTED_CTX_METHODS
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    assert "register_placement_provider" in HOST_UNSUPPORTED_CTX_METHODS
    assert "register_placement_provider" not in HOST_OBJECT_BASES

    assert placement_registry.get_active_provider({}) is None

    manager = PluginManager()
    ctx = PluginContext(PluginManifest(name="rw", source="user"), manager)
    p1 = _DummyPlacementProvider("Remote-Workers", rev=1)
    h1 = ctx.register_placement_provider(p1)
    try:
        assert h1 is not None and h1.kind == "placement_provider"
        assert placement_registry.get_active_provider({}) is p1
        assert placement_registry.get_active_provider({"provider": "none"}) is None
        with pytest.raises(PlacementError) as missing:
            placement_registry.get_active_provider({"provider": "unknown"})
        assert missing.value.code == "PROVIDER_UNAVAILABLE"

        p2 = _DummyPlacementProvider("other-fleet", rev=1)
        h2 = ctx.register_placement_provider(p2)
        try:
            with pytest.raises(PlacementError) as ambig:
                placement_registry.get_active_provider({})
            assert ambig.value.code == "AMBIGUOUS_PROVIDER"
            assert placement_registry.get_active_provider({"provider": "other-fleet"}) is p2
        finally:
            if h2 is not None:
                h2.dispose()
    finally:
        if h1 is not None:
            h1.dispose()
    assert placement_registry.get_active_provider({}) is None


def test_schema_merge_rejects_collisions_and_cache_key_tracks_gen_and_rev(monkeypatch):
    from tools import delegate_task_tool, schemas as tool_schemas

    base_key = tool_schemas._tool_defs_cache_key(None, None, False)
    base_props = set(
        delegate_task_tool._build_dynamic_schema_overrides()["parameters"]["properties"]["tasks"]["items"]["properties"]
    )

    deleg = _DummyDelegationProvider("deleg-test", {"option": {"type": "string"}})
    delegation_registry.register_provider(deleg)
    monkeypatch.setattr(delegate_task_tool.delegate_tool_config, "_load_config", lambda: {"backend": "deleg-test"})
    try:
        prov = _DummyPlacementProvider(
            "rw",
            rev=1,
            params={
                "execution_profile": {"type": "string", "enum": ["macos", "gpu"]},
                "goal": {"type": "string"},  # collides with core
                "option": {"type": "string"},  # collides with delegation provider
                "device": {"type": "string"},  # forbidden
                "BadName": {"type": "string"},  # invalid regex
            },
            desc="Use execution_profile when a specific OS or tool is needed.",
        )
        placement_registry.register_provider(prov)
        key_r1 = tool_schemas._tool_defs_cache_key(None, None, False)
        assert key_r1 != base_key

        built = delegate_task_tool._build_dynamic_schema_overrides()
        props = built["parameters"]["properties"]["tasks"]["items"]["properties"]
        assert "execution_profile" in props
        assert props["execution_profile"]["enum"] == ["macos", "gpu"]
        assert "option" in props and props["option"] == {"type": "string"}
        assert "device" not in props
        assert "BadName" not in props
        assert props["goal"] != {"type": "string"}
        assert "execution_profile when a specific OS" in built["description"]

        # Bumping rule_revision invalidates the cache key without re-registering.
        prov._rev = 2
        key_r2 = tool_schemas._tool_defs_cache_key(None, None, False)
        assert key_r2 != key_r1
    finally:
        delegation_registry.restore_registration("deleg-test", deleg, None)

    placement_registry._reset_for_tests()
    after_props = set(
        delegate_task_tool._build_dynamic_schema_overrides()["parameters"]["properties"]["tasks"]["items"]["properties"]
    )
    assert after_props == base_props


def test_routes_strip_owned_placement_keys_before_route_one(monkeypatch):
    prov = _DummyPlacementProvider(
        "rw",
        params={"execution_profile": {"type": "string", "enum": ["macos"]}},
    )
    placement_registry.register_provider(prov)

    from agent.subagents import routes as routes_mod

    monkeypatch.setattr(routes_mod, "_resolve_delegation_credentials", lambda _cfg, _pa: {"model": "m", "provider": "p", "base_url": "u"})
    task = {"goal": "Build the macOS app", "execution_profile": "macos"}
    routes, err = resolve_task_routes([task], {}, SimpleNamespace())
    assert err is None
    assert len(routes) == 1 and routes[0].error is None
    # Original task dict keeps placement param for plan_task_placements.
    assert task["execution_profile"] == "macos"
    assert routes[0].request == {}

    # Truly unknown parameter is still rejected.
    bad_routes, err2 = resolve_task_routes([{"goal": "Build app", "bogus_key": "x"}], {}, SimpleNamespace())
    assert err2 is None
    assert bad_routes[0].error is not None


def test_tool_snapshot_pins_and_restores_placement(monkeypatch):
    from agent import tool_snapshot

    prov = _DummyPlacementProvider("rw", rev=4, params={"execution_profile": {"type": "string"}})
    placement_registry.register_provider(prov)

    ddef = {
        "type": "function",
        "function": {
            "name": "delegate_task",
            "parameters": {
                "properties": {"tasks": {"items": {"properties": {"goal": {}, "execution_profile": {}}}}}
            },
        },
    }
    saved_pins: list[dict] = []

    class _FakeDB:
        def update_session_tool_names(self, _sid, pin):
            saved_pins.append(pin)

    agent = SimpleNamespace(tools=[ddef], _session_db=_FakeDB(), session_id="sess-1", _delegation_backend="default")
    tool_snapshot.persist_agent_tool_names(agent)
    assert len(saved_pins) == 1
    assert saved_pins[0]["placement"] == {"provider": "rw", "rule_revision": 4, "params": ["execution_profile"]}

    # Adopting on a restored agent with matching delegate_task restores _placement_pin.
    agent2 = SimpleNamespace(tools=[ddef])
    sub_placement.adopt_built_placement(agent2, [ddef], saved_pins[0]["placement"])
    assert sub_placement.pinned_placement_provider_name(agent2) == "rw"
    assert sub_placement.owned_placement_param_names(agent2) == frozenset({"execution_profile"})

    # A mismatched delegate_task schema does NOT adopt the new pin.
    agent3 = SimpleNamespace(tools=[{"type": "function", "function": {"name": "delegate_task", "parameters": {}}}])
    sub_placement.adopt_built_placement(agent3, [ddef], saved_pins[0]["placement"])
    assert sub_placement.pinned_placement_provider_name(agent3) == ""


def test_undone_tool_refresh_restores_the_placement_pin(monkeypatch):
    """A compaction that does not commit takes back the rule revision its tool refresh adopted, and re-pins it."""
    from agent import tool_snapshot
    from tools import schemas

    prov = _DummyPlacementProvider("rw", rev=4, params={"execution_profile": {"type": "string"}})
    placement_registry.register_provider(prov)
    ddef = {
        "type": "function",
        "function": {
            "name": "delegate_task",
            "parameters": {"properties": {"tasks": {"items": {"properties": {"goal": {}, "execution_profile": {}}}}}},
        },
    }
    monkeypatch.setattr(schemas, "get_tool_definitions", lambda **_kw: [ddef])
    pins: list[dict] = []
    db = SimpleNamespace(update_session_tool_names=lambda _sid, pin: pins.append(pin))
    agent = SimpleNamespace(tools=[ddef], valid_tool_names={"delegate_task"}, _session_db=db, session_id="sess-undo")
    tool_snapshot.persist_agent_tool_names(agent)

    prov._rev = 5  # same schema, new rules: only the placement pin moves
    undo: dict = {}
    assert tool_snapshot.refresh_agent_mcp_tools(agent, content_aware=True, undo=undo) == set()
    tool_snapshot.undo_tool_refresh(agent, undo)

    assert [pin["placement"]["rule_revision"] for pin in pins] == [4, 5, 4]
    assert sub_placement.pinned_placement_pin(agent)["rule_revision"] == 4


def _delegate_def(*params: str) -> dict[str, Any]:
    items = {"properties": {name: {} for name in ("goal", *params)}}
    return {"type": "function", "function": {"name": "delegate_task", "parameters": {"properties": {"tasks": {"items": items}}}}}


def test_undone_tool_refresh_keeps_a_local_session_local(monkeypatch):
    """A session settled before any provider existed stays local once the refresh that found one is undone."""
    from agent import tool_snapshot
    from tools import schemas

    pins: list[dict] = []
    db = SimpleNamespace(update_session_tool_names=lambda _sid, pin: pins.append(pin))
    agent = SimpleNamespace(tools=[_delegate_def()], valid_tool_names={"delegate_task"}, _session_db=db, session_id="s-local")
    tool_snapshot.persist_agent_tool_names(agent)

    planned: list[Any] = []

    def _plan(task, _config):
        planned.append(task)
        return PlacementPlan(kind="device", target_id="device:w1")

    fleet = _DummyPlacementProvider("fleet", params={"execution_profile": {"type": "string"}}, plan_fn=_plan)
    placement_registry.register_provider(fleet)
    monkeypatch.setattr(schemas, "get_tool_definitions", lambda **_kw: [_delegate_def("execution_profile")])
    undo: dict = {}
    tool_snapshot.refresh_agent_mcp_tools(agent, content_aware=True, undo=undo)
    tool_snapshot.undo_tool_refresh(agent, undo)
    assert [pin["placement"]["provider"] for pin in pins] == ["local", "fleet", "local"]

    def place(owner):
        return sub_placement.plan_task_placements([{"goal": "compile"}], [TaskRoute({}, {})], owner)

    # The live session and one rebuilt from its stored pin both route locally.
    restored = SimpleNamespace(tools=[_delegate_def()])
    sub_placement.adopt_built_placement(restored, [_delegate_def()], pins[-1]["placement"])
    for owner in (agent, restored):
        routes, provider, plans, err = place(owner)
        assert (provider, plans, err, routes[0].error) == (None, None, None, None)
    assert not planned
    # A session stored before local pins existed has none recorded and still follows the active provider.
    assert place(SimpleNamespace(_placement_pin=None))[1] is fleet


def test_first_delegate_task_appended_to_a_kept_prefix_adopts_its_provider():
    """A file-only refresh settles no placement, so delegation added later routes on the provider in its schema."""
    from agent.tool_snapshot import refresh_agent_mcp_tools

    agent = SimpleNamespace(tools=[], valid_tool_names=set())
    refresh_agent_mcp_tools(agent, enabled_override=["file"])
    assert "delegate_task" not in agent.valid_tool_names
    assert sub_placement.pinned_placement_pin(agent) is None

    placement_registry.register_provider(
        _DummyPlacementProvider("fleet", params={"execution_profile": {"type": "string"}}))
    refresh_agent_mcp_tools(agent, enabled_override=["file", "delegation"], preserve_prefix=True)

    delegate = next(t for t in agent.tools if t["function"]["name"] == "delegate_task")
    assert "execution_profile" in delegate["function"]["parameters"]["properties"]["tasks"]["items"]["properties"]
    assert sub_placement.pinned_placement_provider_name(agent) == "fleet"
    routes, err = resolve_task_routes([{"goal": "Build", "execution_profile": "macos"}], {}, agent)
    assert err is None and routes[0].error is None


def test_unresolvable_provider_is_not_settled_as_local():
    """Ambiguity must keep refusing tasks, never pin the session to this machine."""
    for name in ("one", "two"):
        placement_registry.register_provider(_DummyPlacementProvider(name))
    agent = SimpleNamespace(tools=[_delegate_def()])
    sub_placement.settle_placement_pin(agent)
    assert not hasattr(agent, "_placement_pin")
    assert sub_placement.plan_task_placements([{"goal": "g"}], [TaskRoute({}, {})], agent)[3]


@pytest.mark.parametrize("pinned", [True, False])
def test_parameter_owned_by_delegation_is_ignored_by_placement(monkeypatch, pinned):
    from agent.subagents import config as sub_config
    from agent.subagents import routes as routes_mod

    deleg = _DummyDelegationProvider("deleg-test", {"option": {"type": "string", "enum": ["fast"]}})
    delegation_registry.register_provider(deleg)
    monkeypatch.setattr(sub_config, "_load_config", lambda: {"backend": "deleg-test"})
    monkeypatch.setattr(routes_mod, "_resolve_delegation_credentials", lambda _c, _p: {"model": "m", "provider": "p", "base_url": "u"})
    seen: list[dict[str, Any]] = []

    def _plan(task, _config):
        seen.append(dict(task))
        return PlacementPlan(kind="device", target_id="device:w1")

    placement_registry.register_provider(_DummyPlacementProvider(
        "rw",
        params={"option": {"type": "string", "enum": ["gpu"]}, "profile": {"type": "string", "enum": ["mac"]}},
        plan_fn=_plan,
    ))
    try:
        parent = SimpleNamespace(tools=[_delegate_def("option", "profile")])
        if pinned:
            sub_placement.settle_placement_pin(parent)
            assert parent._placement_pin["params"] == ["profile"]
            assert (sub_placement.capture_placement_pin() or {})["params"] == ["profile"]
        tasks = [{"goal": "g", "option": "fast", "profile": "mac"}]
        routes, err = resolve_task_routes(tasks, {"backend": "deleg-test"}, parent)
        assert err is None and routes[0].error is None
        routes, _provider, plans, err = sub_placement.plan_task_placements(tasks, routes, parent)
        assert err is None and routes[0].error is None
        assert plans is not None and plans[0] is not None
        assert "option" not in seen[0] and seen[0]["profile"] == "mac"
    finally:
        delegation_registry.restore_registration("deleg-test", deleg, None)


def test_seed_device_teardown_7_step_order_idempotent_and_deferred(monkeypatch):
    from terminal_backends import lifecycle
    from tools import terminal_tool
    from tools.builtin.files import state as file_state, tool as file_tool
    from tools.user_device import binding as ud_binding, dispatch as ud_dispatch, routes as ud_routes

    events: list[str] = []
    cancel_calls = 0

    class _FakeRoute:
        descriptor = {"device_id": "untrusted-desc", "os": "linux", "cwd": "/remote/work"}

        def __init__(self) -> None:
            self._withdrawn = False

        @property
        def withdrawn(self) -> bool:
            return self._withdrawn

        @withdrawn.setter
        def withdrawn(self, val: bool) -> None:
            self._withdrawn = val
            if val:
                events.append("1:withdrawn")

        def connected(self) -> bool:
            return True

    route = _FakeRoute()

    def _on_cancel():
        nonlocal cancel_calls
        cancel_calls += 1

    handle = PlacementHandle(
        enrolled_target_id="device:worker-1",
        kind="device",
        worker_id="worker-1\x1b[31m",
        route=route,
        remote_cwd="/remote/repo",
        os_name="linux",
        arch="amd64",
        allow_cua=False,  # downgrade even though plan.allow_cua=True
        path_hints={"blender": "/usr/bin/blender\nrm -rf /"},
        release_fn=lambda: events.append("7:release_fn"),
        cancel_fn=_on_cancel,
    )
    handle.shell = "bash"
    prov = _DummyPlacementProvider("rw", acquire_fn=lambda plan, tid, sid: handle)
    plan = PlacementPlan(kind="device", allow_cua=True)

    child = SimpleNamespace(
        session_id="child-sess",
        _placement_plan=plan,
        _placement_provider=prov,
        _delegate_resume=None,
        _interrupt_requested=False,
        tool_progress_callback=None,
        tools=[
            {"type": "function", "function": {"name": "terminal"}},
            {"type": "function", "function": {"name": "computer_use"}},
        ],
        valid_tool_names={"terminal", "computer_use"},
        enabled_toolsets=["terminal", "file", "computer_use"],
        disabled_toolsets=[],
    )
    parent = SimpleNamespace(session_id="parent-sess", _current_task_id="parent-task")
    run = _ChildRun(child, parent, 0, "Run build", "sa-placed-1", None)

    monkeypatch.setattr(terminal_tool, "_qualify_task_key", lambda tid: f"prof:{tid}")
    monkeypatch.setattr(ud_routes, "forget_route", lambda r: events.append("2:forget_route"))
    monkeypatch.setattr(lifecycle, "_evict_environment_for_task", lambda tid: events.append(f"3:evict:{tid}"))
    monkeypatch.setattr(file_tool, "clear_file_ops_cache", lambda tid=None: events.append(f"4:clear_cache:{tid}"))
    orig_clear_overrides = terminal_tool.clear_task_env_overrides
    monkeypatch.setattr(
        terminal_tool,
        "clear_task_env_overrides",
        lambda tid: (events.append(f"5:clear_overrides:{tid}"), orig_clear_overrides(tid)),
    )
    orig_unmark = sub_placement.unmark_placed_task
    monkeypatch.setattr(
        sub_placement,
        "unmark_placed_task",
        lambda tid: (events.append(f"6:unmark:{tid}"), orig_unmark(tid)),
    )

    registered_routes: list[tuple[str, Any]] = []
    monkeypatch.setattr(ud_binding, "register_env_route", lambda tid, r: registered_routes.append((tid, r)))

    run.seed_workspace()
    assert run.child_task_id == "sa-placed-1"
    assert run.child_target_id == "device:worker-1"
    assert run.worktree_info is None
    assert registered_routes == [("sa-placed-1", route)]
    assert terminal_tool.resolve_task_overrides("sa-placed-1") == {"env_type": "device"}
    assert file_state.resolve_target_for_task("sa-placed-1") == ("device:worker-1", False)
    assert "[REMOTE WORKSPACE]" in run.goal
    assert "worker=worker-1[31m" in run.goal
    assert "\x1b" not in run.goal
    assert "Tool paths: blender=/usr/bin/blenderrm -rf /" in run.goal

    # handle.allow_cua=False stripped computer_use even though plan.allow_cua=True.
    assert "computer_use" not in child.valid_tool_names
    assert [t["function"]["name"] for t in child.tools] == ["terminal"]
    assert "computer_use" in child.disabled_toolsets

    # Explicit device= switching is refused (including device="agent").
    called = []
    for bad_dev in ("agent", "user", "mac-studio"):
        res = json.loads(ud_dispatch.device_dispatch("terminal", {"command": "id", "device": bad_dev}, {"task_id": "sa-placed-1"}, None, lambda a, k: called.append(1)))
        assert res["success"] is False and "not allowed" in res["error"]
    assert called == []

    # Interrupt hook invokes cancel_fn exactly once.
    _signal_child_stop(child)
    _signal_child_stop(child)
    assert cancel_calls == 1

    # Deferred cleanup waits until the worker future finishes.
    fut: concurrent.futures.Future = concurrent.futures.Future()
    run.deferred_future = fut
    hb = SimpleNamespace(stop=lambda: None)
    monkeypatch.setattr("agent.subagents.child_run._close_child", lambda *_a, **_kw: None)
    run.cleanup(heartbeat=hb, child_pool=None, leased_cred_id=None, close_deferred=True)
    assert events == []
    fut.set_result({"interrupted": True})
    assert events == [
        "1:withdrawn",
        "2:forget_route",
        "3:evict:sa-placed-1",
        "4:clear_cache:sa-placed-1",
        "4:clear_cache:prof:sa-placed-1",
        "5:clear_overrides:sa-placed-1",
        "6:unmark:sa-placed-1",
        "7:release_fn",
    ]
    # Idempotent: second release does nothing.
    sub_placement.release_placed_workspace(run)
    assert len(events) == 8
    assert not sub_placement.is_placed_task("sa-placed-1")
    assert file_state.resolve_target_for_task("sa-placed-1") == ("", False)


def test_seed_ssh_resolves_overrides_inside_core_and_rejects_unknown(monkeypatch):
    from tools import terminal_tool
    from tools.user_device import machines as ud_machines

    monkeypatch.setattr(
        ud_machines,
        "list_agent_machines",
        lambda: ({"id": "mac", "label": "Mac", "host": "203.0.113.9", "user": "alice", "port": 22, "key_path": "/k"},),
    )
    released: list[str] = []
    prov = _DummyPlacementProvider(
        "rw",
        acquire_fn=lambda plan, tid, sid: PlacementHandle(
            enrolled_target_id="ssh:mac",
            kind="ssh",
            ssh_machine_id="mac",
            remote_cwd="~/work",
            allow_cua=True,  # must be forced False for SSH
            release_fn=lambda: released.append("mac"),
        ),
    )
    child = SimpleNamespace(
        session_id="cs", _placement_plan=PlacementPlan(kind="ssh", allow_cua=True), _placement_provider=prov,
        _delegate_resume=None, _interrupt_requested=False, tool_progress_callback=None,
    )
    run = _ChildRun(child, SimpleNamespace(session_id="ps", _current_task_id="pt"), 0, "g", "sa-ssh-1", None)
    run.seed_workspace()
    overrides = terminal_tool.resolve_task_overrides("sa-ssh-1")
    assert overrides["env_type"] == "ssh"
    assert overrides["ssh_host"] == "203.0.113.9"
    assert overrides["ssh_sync_files"] is False
    assert overrides["ssh_passthrough_env"] is False
    placed_state = sub_placement.get_placed_task("sa-ssh-1")
    assert placed_state is not None and placed_state.allow_cua is False
    sub_placement.release_placed_workspace(run)
    assert released == ["mac"]

    # Unknown SSH machine fails closed AND still runs release_fn.
    bad_released: list[str] = []
    bad_prov = _DummyPlacementProvider(
        "rw",
        acquire_fn=lambda plan, tid, sid: PlacementHandle(
            enrolled_target_id="ssh:nope", kind="ssh", ssh_machine_id="nope",
            release_fn=lambda: bad_released.append("nope"),
        ),
    )
    bad_child = SimpleNamespace(
        session_id="cs", _placement_plan=PlacementPlan(kind="ssh"), _placement_provider=bad_prov,
        _delegate_resume=None, _interrupt_requested=False, tool_progress_callback=None,
    )
    bad_run = _ChildRun(bad_child, SimpleNamespace(session_id="ps", _current_task_id="pt"), 0, "g", "sa-ssh-bad", None)
    with pytest.raises(PlacementError) as exc:
        bad_run.seed_workspace()
    assert exc.value.code == "SSH_MACHINE_UNAVAILABLE"
    assert bad_released == ["nope"]


def test_non_placed_worktree_runs_inside_child_profile_scope(monkeypatch):
    from agent.subagents import child_run as cr_mod

    in_scope: list[bool] = []
    active = False

    class _Scope:
        def __enter__(self):
            nonlocal active
            active = True

        def __exit__(self, *args):
            nonlocal active
            active = False

    from agent.subagents import routes as routes_mod

    monkeypatch.setattr(routes_mod, "child_profile_scope", lambda _child: _Scope())
    monkeypatch.setattr(cr_mod, "_create_isolated_worktree", lambda *a, **kw: in_scope.append(active) or None)
    child = SimpleNamespace(_delegate_continue_workspace=None, _delegate_resume=None, tool_progress_callback=None)
    run = _ChildRun(child, SimpleNamespace(_current_task_id=None), 0, "g", "sa-local-1", None)
    run.seed_workspace()
    assert in_scope == [True]


def test_continue_refused_in_memory_and_persisted_post_restart(tmp_path):
    from persistence_assembly import open_persistence, profile_scope

    # In-memory refusal for manual and auto continue.
    sub_placement.record_placed_subagent("sa-mem-1", "parent-1")
    parent = SimpleNamespace(session_id="parent-1")
    res_manual = json.loads(continue_subagent("sa-mem-1", "next", parent, background=False))
    res_auto = json.loads(continue_subagent("sa-mem-1", "next", parent, background=False, auto=True))
    assert "cannot be continued" in res_manual["error"]
    assert "cannot be continued" in res_auto["error"]

    # Post-restart refusal via persisted sessions.model_config._remote_placed = True.
    home = tmp_path / "profile"
    home.mkdir()
    scope = profile_scope(home=home)
    with open_persistence(scope, eager=True) as store:
        from agent.subagents.sessions import SUBAGENT_ID_KEY
        from persistence.conversation.sessions import NewSession
        from persistence.core.identity import SessionId

        parent_id = SessionId("parent-persisted")
        child_id = SessionId("child-persisted-1")
        store.sessions.create(NewSession(session_id=parent_id, source="cli"))
        store.sessions.create(
            NewSession(
                session_id=child_id,
                source="subagent",
                model="m",
                parent_session_id=parent_id,
                model_config={
                    "_delegate_from": "parent-persisted",
                    SUBAGENT_ID_KEY: "sa-persisted-1",
                    sub_placement.REMOTE_PLACED_KEY: True,
                },
            )
        )
        sub_placement._reset_placed_state_for_tests()
        parent_restarted = SimpleNamespace(session_id="parent-persisted", _session_db=store)
        res_post = json.loads(continue_subagent("sa-persisted-1", "resume me", parent_restarted, background=False))
        assert "cannot be continued" in res_post["error"]


def test_toolset_intersection_and_suppress_local_workspace_hint(monkeypatch):
    from agent.subagents import spawn as spawn_mod

    plan_no_cua = PlacementPlan(kind="device", allow_cua=False)
    assert sub_placement.cap_placed_requested_toolsets(None, plan_no_cua) == ["terminal", "file"]
    assert sub_placement.cap_placed_requested_toolsets(["terminal", "web", "computer_use"], plan_no_cua) == ["terminal"]
    with pytest.raises(ValueError):
        sub_placement.cap_placed_requested_toolsets(["web"], plan_no_cua)

    plan_cua = PlacementPlan(kind="device", allow_cua=True)
    assert sub_placement.cap_placed_requested_toolsets(None, plan_cua) == ["terminal", "file", "computer_use"]
    enabled, disabled = sub_placement.finalize_placed_child_toolsets(["terminal", "mcp-foo", "computer_use"], [], plan_no_cua)
    assert enabled == ["terminal"]
    assert "code_execution" in disabled and "computer_use" in disabled

    # plan_task_placements fails closed per task on PlacementError.
    prov = _DummyPlacementProvider(
        "rw",
        params={"execution_profile": {"type": "string", "enum": ["macos"]}},
        plan_fn=lambda t, c: (_ for _ in ()).throw(PlacementError("No mac online", code="CAPABILITY_UNAVAILABLE"))
        if t["index"] == 0
        else PlacementPlan(kind="device"),
    )
    placement_registry.register_provider(prov)
    r0, r1 = TaskRoute({}, {}), TaskRoute({}, {})
    new_routes, used_prov, plans, fatal = sub_placement.plan_task_placements(
        [{"goal": "a", "execution_profile": "macos"}, {"goal": "b"}],
        [r0, r1],
        SimpleNamespace(),
    )
    assert fatal is None
    assert used_prov is prov
    assert new_routes[0].error and "No mac online" in new_routes[0].error
    assert new_routes[1].error is None and plans is not None and plans[1] is not None and plans[1].is_remote

    # Verify _build_child_agent suppresses parent local workspace hint when placement_plan is set.
    seen_hints: list[Any] = []
    monkeypatch.setattr(spawn_mod, "_resolve_workspace_hint", lambda _pa: "/secret/host/repo")
    orig_prompt = spawn_mod._build_child_system_prompt
    monkeypatch.setattr(
        spawn_mod,
        "_build_child_system_prompt",
        lambda **kw: seen_hints.append(kw.get("workspace_path")) or orig_prompt(**kw),
    )
    monkeypatch.setattr(
        spawn_mod,
        "_resolve_child_runtime",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("stop-after-prompt")),
    )
    parent = SimpleNamespace(enabled_toolsets=["terminal", "file", "web"], disabled_toolsets=[], api_key="k")
    with pytest.raises(RuntimeError, match="stop-after-prompt"):
        spawn_mod._build_child_agent(
            task_index=0, goal="g", context=None, toolsets=None, model=None,
            max_iterations=5, task_count=1, parent_agent=parent, placement_plan=plan_no_cua,
        )
    with pytest.raises(RuntimeError, match="stop-after-prompt"):
        spawn_mod._build_child_agent(
            task_index=0, goal="g", context=None, toolsets=None, model=None,
            max_iterations=5, task_count=1, parent_agent=parent,
        )
    assert seen_hints == [None, "/secret/host/repo"]


def test_pinned_disappeared_param_rejected_never_falls_back_local(monkeypatch):
    """Astra #1: deleting all targets empties the live schema; supplied pinned keys must fail closed."""
    from agent.subagents import routes as routes_mod

    live_targets = ["one", "two"]
    plan_calls: list[dict[str, Any]] = []

    class _DynamicProvider(_DummyPlacementProvider):
        def task_parameters(self, config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
            if not live_targets:
                return {}
            return {
                "execution_profile": {"type": "string", "enum": ["general"]},
                "execution_target": {"type": "string", "enum": list(live_targets)},
            }

        def plan_task(self, task: Mapping[str, Any], config: Mapping[str, Any]) -> Optional[PlacementPlan]:
            plan_calls.append(dict(task))
            target = task.get("execution_target")
            return PlacementPlan(kind="device", target_id=f"device:{target}") if target else None

    prov = _DynamicProvider("remote-workers", rev=3)
    placement_registry.register_provider(prov)
    pin = sub_placement.capture_placement_pin({})
    assert pin is not None and sorted(pin["params"]) == ["execution_profile", "execution_target"]
    parent = SimpleNamespace(_placement_pin=pin)

    # Delete both targets so live task_parameters() is now empty.
    live_targets.clear()
    assert sub_placement.owned_placement_param_names(parent) == frozenset({"execution_profile", "execution_target"})

    # Route resolution strips the pinned key without treating it as an unknown delegation parameter.
    monkeypatch.setattr(routes_mod, "_resolve_delegation_credentials", lambda _c, _p: {"model": "m", "provider": "p", "base_url": "u"})
    tasks = [
        {"goal": "compile a widget", "execution_target": "one"},
        {"goal": "portable local task"},
    ]
    routes, route_err = resolve_task_routes(tasks, {}, parent)
    assert route_err is None and all(r.error is None for r in routes)

    # Planning rejects the supplied disappeared pinned key per task; unpinned portable task stays local.
    updated, used_prov, plans, fatal = sub_placement.plan_task_placements(tasks, routes, parent)
    assert fatal is None
    assert used_prov is None and plans is None
    assert updated[0].error is not None
    assert "execution_target" in updated[0].error and "unavailable" in updated[0].error
    assert updated[1].error is None
    assert len(plan_calls) == 1 and plan_calls[0]["goal"] == "portable local task"


def test_pinned_rule_revision_passed_to_plan_task_and_omitted_kwarg_safe():
    """Astra #9: pass pinned rule_revision (incl. after restore) without breaking older providers."""
    seen_kw: list[Any] = []
    seen_varkw: list[Any] = []
    seen_legacy: list[dict[str, Any]] = []

    class _RevProvider(_DummyPlacementProvider):
        def plan_task(self, task: Mapping[str, Any], config: Mapping[str, Any], *, rule_revision: Any = "MISSING") -> Optional[PlacementPlan]:
            seen_kw.append(rule_revision)
            return PlacementPlan(kind="device", metadata={"rule_revision": rule_revision})

    class _VarKwProvider(_DummyPlacementProvider):
        def plan_task(self, task: Mapping[str, Any], config: Mapping[str, Any], **kwargs: Any) -> Optional[PlacementPlan]:
            seen_varkw.append(kwargs.get("rule_revision", "MISSING"))
            return PlacementPlan(kind="device")

    ddef = {"type": "function", "function": {"name": "delegate_task", "parameters": {"properties": {"tasks": {"items": {"properties": {"goal": {}}}}}}}}
    saved_pin = {"provider": "rw", "rule_revision": 3, "params": []}
    restored = SimpleNamespace(tools=[ddef])
    sub_placement.adopt_built_placement(restored, [ddef], saved_pin)

    # Explicit rule_revision kwarg receives pinned revision 3 even after provider advances to 4.
    prov_rev = _RevProvider("rw", rev=4)
    placement_registry.register_provider(prov_rev)
    sub_placement.plan_task_placements([{"goal": "compile"}], [TaskRoute({}, {})], restored)
    # Unpinned caller omits rule_revision.
    sub_placement.plan_task_placements([{"goal": "compile"}], [TaskRoute({}, {})], SimpleNamespace())
    assert seen_kw == [3, "MISSING"]

    # **kwargs provider also receives pinned revision 3.
    placement_registry._reset_for_tests()
    placement_registry.register_provider(_VarKwProvider("rw", rev=4))
    sub_placement.plan_task_placements([{"goal": "compile"}], [TaskRoute({}, {})], restored)
    assert seen_varkw == [3]

    # Legacy provider without rule_revision kwarg is called cleanly without TypeError.
    placement_registry._reset_for_tests()
    placement_registry.register_provider(_DummyPlacementProvider("rw", rev=4, plan_fn=lambda t, c: seen_legacy.append(dict(t)) or None))
    rt, _p, _ps, fatal = sub_placement.plan_task_placements([{"goal": "compile"}], [TaskRoute({}, {})], restored)
    assert fatal is None and rt[0].error is None and len(seen_legacy) == 1


def test_cache_key_tracks_task_parameters_and_schema_revision_not_telemetry():
    """Astra #10: capability-derived schema changes invalidate cache key; telemetry does not."""
    from tools import schemas as tool_schemas

    state = {"profiles": ["general"], "online": True, "load": 0.1, "schema_rev": 1}

    class _CapProvider(_DummyPlacementProvider):
        @property
        def schema_revision(self) -> int:
            return int(state["schema_rev"])

        def task_parameters(self, config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
            return {"execution_profile": {"type": "string", "enum": list(state["profiles"])}}

    placement_registry.register_provider(_CapProvider("rw", rev=1))
    k1 = tool_schemas._tool_defs_cache_key(None, None, False)
    assert k1 is not None

    # Telemetry/online status churn does not change task_parameters -> same key.
    state["online"] = False
    state["load"] = 7.5
    assert tool_schemas._tool_defs_cache_key(None, None, False) == k1

    # Adding a probed capability changes task_parameters without bumping rule_revision -> fresh key.
    state["profiles"] = ["general", "swift-only"]
    k2 = tool_schemas._tool_defs_cache_key(None, None, False)
    assert k2 != k1

    # Bumping schema_revision also produces a fresh key.
    state["schema_rev"] = 2
    k3 = tool_schemas._tool_defs_cache_key(None, None, False)
    assert k3 != k2


@pytest.mark.parametrize(
    ("final_entry", "expected"),
    [
        ({"status": "completed", "exit_code": 0}, ("ok", 0, None)),
        ({"status": "failed", "exit_code": 127, "error": "boom"}, ("failed", 127, "boom")),
        ({"status": "error", "error": "crash"}, ("failed", None, "crash")),
        ({"status": "interrupted", "error": "stopped"}, ("cancelled", None, "stopped")),
        ({"status": "timeout", "error": "timed out"}, ("timeout", None, "timed out")),
    ],
)
def test_release_propagates_outcome_kwargs_and_preserves_subset_and_zero_arg(final_entry, expected):
    """Astra #8 / Mythos H-2: propagate actual child outcome to release_fn when accepted."""
    recorded_full: list[tuple[Any, Any, Any]] = []
    recorded_pair: list[tuple[Any, Any]] = []
    recorded_zero: list[str] = []

    def _run_with(release_fn):
        child = SimpleNamespace(session_id="cs", _interrupt_requested=False)
        run = _ChildRun(child, SimpleNamespace(session_id="ps"), 0, "g", "sa-out", None)
        run.child_task_id = "sa-out"
        run._placement_handle = PlacementHandle(enrolled_target_id="device:w1", release_fn=release_fn)
        run.final_entry = dict(final_entry)
        sub_placement.release_placed_workspace(run)

    _run_with(lambda *, status="ok", exit_code=None, error=None: recorded_full.append((status, exit_code, error)))
    _run_with(lambda *, status="ok", exit_code=None: recorded_pair.append((status, exit_code)))
    _run_with(lambda: recorded_zero.append("called"))

    assert recorded_full == [expected]
    assert recorded_pair == [(expected[0], expected[1])]
    assert recorded_zero == ["called"]


def test_seed_failure_releases_with_failed_status(monkeypatch):
    from tools.user_device import machines as ud_machines

    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(ud_machines, "list_agent_machines", lambda: ())
    prov = _DummyPlacementProvider(
        "rw",
        acquire_fn=lambda plan, tid, sid: PlacementHandle(
            enrolled_target_id="ssh:missing",
            kind="ssh",
            ssh_machine_id="missing",
            release_fn=lambda **kw: seen.append(kw),
        ),
    )
    child = SimpleNamespace(
        session_id="cs", _placement_plan=PlacementPlan(kind="ssh"), _placement_provider=prov,
        _delegate_resume=None, _interrupt_requested=False, tool_progress_callback=None,
    )
    run = _ChildRun(child, SimpleNamespace(session_id="ps", _current_task_id="pt"), 0, "g", "sa-fail", None)
    with pytest.raises(PlacementError):
        run.seed_workspace()
    assert len(seen) == 1
    assert seen[0]["status"] == "failed"
    assert seen[0]["error"]


def test_mark_placed_task_isolates_qualified_scopes_without_raw_alias(monkeypatch):
    """Astra #13: same task key under two profile scopes must not collide via a raw alias."""
    from tools import terminal_tool
    from tools.builtin.files import state as file_state

    for scope, wid in (("A", "one"), ("B", "two")):
        monkeypatch.setattr(terminal_tool, "_qualify_task_key", lambda t, s=scope: f"{s}:{t}")
        sub_placement.mark_placed_task("child", enrolled_target_id=f"device:{wid}")

    # Raw alias must not be written when qualified key differs.
    assert file_state.get_task_target("child") == ("", False)

    monkeypatch.setattr(terminal_tool, "_qualify_task_key", lambda t: f"A:{t}")
    placed_a = sub_placement.get_placed_task("child")
    assert placed_a is not None and placed_a.enrolled_target_id == "device:one"
    assert file_state.resolve_target_for_task("child") == ("device:one", False)

    # Unmarking scope B must leave scope A intact.
    monkeypatch.setattr(terminal_tool, "_qualify_task_key", lambda t: f"B:{t}")
    sub_placement.unmark_placed_task("child")
    monkeypatch.setattr(terminal_tool, "_qualify_task_key", lambda t: f"A:{t}")
    assert file_state.resolve_target_for_task("child") == ("device:one", False)

    # Unrelated scope C does not inherit any binding.
    monkeypatch.setattr(terminal_tool, "_qualify_task_key", lambda t: f"C:{t}")
    assert file_state.resolve_target_for_task("child") == ("", False)


def test_is_placed_subagent_fails_closed_on_store_error_and_post_reset(monkeypatch, tmp_path):
    """Mythos M-7: persisted _remote_placed refuses after reset AND store read errors fail closed."""
    from contextlib import contextmanager
    from agent.subagents import continuation as cont_mod
    from persistence_assembly import open_persistence, profile_scope

    home = tmp_path / "profile-m7"
    home.mkdir()
    with open_persistence(profile_scope(home=home), eager=True) as store:
        from agent.subagents.sessions import SUBAGENT_ID_KEY
        from persistence.conversation.sessions import NewSession
        from persistence.core.identity import SessionId

        store.sessions.create(NewSession(session_id=SessionId("p-m7"), source="cli"))
        store.sessions.create(
            NewSession(
                session_id=SessionId("c-m7"),
                source="subagent",
                model="m",
                parent_session_id=SessionId("p-m7"),
                model_config={
                    "_delegate_from": "p-m7",
                    SUBAGENT_ID_KEY: "sa-m7",
                    sub_placement.REMOTE_PLACED_KEY: True,
                },
            )
        )
        parent = SimpleNamespace(session_id="p-m7", _session_db=store)
        sub_placement._reset_placed_state_for_tests()
        assert sub_placement.is_placed_subagent("sa-m7", parent) is True

        # Store read exception -> is_placed_subagent raises PlacementError, continue_subagent refuses.
        @contextmanager
        def _broken_store(_pa):
            raise OSError("disk I/O error")
            yield  # pragma: no cover

        monkeypatch.setattr(cont_mod, "_transcript_store", _broken_store)
        with pytest.raises(PlacementError) as exc:
            sub_placement.is_placed_subagent("sa-unknown", parent)
        assert exc.value.code == "PLACEMENT_STORE_UNAVAILABLE"

        refused = json.loads(continue_subagent("sa-unknown", "resume", parent, background=False))
        assert "error" in refused and "cannot be continued" in refused["error"]

        with pytest.raises(ValueError, match="cannot be continued"):
            sub_placement.check_rebuild_not_placed([{"subagent_id": "sa-unknown"}], 0, parent)

        # Store returning None when a Persistence store is attached also fails closed.
        @contextmanager
        def _none_store(_pa):
            yield None

        monkeypatch.setattr(cont_mod, "_transcript_store", _none_store)
        with pytest.raises(PlacementError) as exc_none:
            sub_placement.is_placed_subagent("sa-unknown", parent)
        assert exc_none.value.code == "PLACEMENT_STORE_UNAVAILABLE"


def test_build_environment_hints_omits_local_host_and_cwd_for_placed_tasks(monkeypatch, tmp_path):
    """t3a prompt hygiene: placed remote tasks must never receive the parent's CWD or host hints."""
    from agent import prompt_builder as pb, system_prompt as sp
    from tools.builtin.files import state as file_state

    parent_dir = tmp_path / "secret-parent-repo"
    parent_dir.mkdir()
    monkeypatch.delenv("TERMINAL_ENV", raising=False)
    monkeypatch.setenv("TERMINAL_CWD", str(parent_dir))
    monkeypatch.setattr(pb, "is_wsl", lambda: False)
    monkeypatch.setattr(pb, "_bot_screen_hint", lambda: "Bot Screen: :99")

    # Non-placed task still receives host CWD and hints.
    local_hints = pb.build_environment_hints()
    assert f"Current working directory: {parent_dir}" in local_hints
    assert "Host:" in local_hints

    # Placed task via bind_placed_task context omits all host-local hints.
    sub_placement.mark_placed_task("sa-env-1", enrolled_target_id="device:w-alpha")
    with sub_placement.bind_placed_task("sa-env-1"):
        placed_hints = pb.build_environment_hints()
    assert placed_hints == ""
    assert str(parent_dir) not in placed_hints

    # Explicit task_id argument and ContextVar target binding also omit host-local hints.
    assert pb.build_environment_hints(task_id="sa-env-1") == ""
    with file_state.bind_target_id("device:w-alpha"):
        assert pb.build_environment_hints() == ""

    # system_prompt helper omits hints for agents carrying a remote _placement_plan or placed task_id.
    assert sp._environment_hints_for_agent(SimpleNamespace(_placement_plan=PlacementPlan(kind="device"))) == ""
    assert sp._environment_hints_for_agent(SimpleNamespace(_current_task_id="sa-env-1")) == ""
    assert str(parent_dir) in sp._environment_hints_for_agent(SimpleNamespace(_current_task_id="local-task"))
