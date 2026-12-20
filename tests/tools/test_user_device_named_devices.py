"""Plugin-registered named devices: registry helpers, schema pinning, CUA gating, dispatch, prompt, and cache keys."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent import placement_registry
from agent.conversation_loop import _stored_prompt_matches_runtime
from agent.placement_provider import PlacementPlan, PlacementProvider
from agent.user_device_prompt import (
    CONNECTED_MACHINES_HEADER,
    agent_user_device_block,
    connected_machines_block,
    stored_prompt_matches_device,
)
from approval.boundary import _device_availability
from hermes_cli import gateway_connections as store
from tools.builtin.files import state as file_state
from tools.registry import registry
from tools.schemas import get_tool_definitions
from tools.terminal_tool import _qualify_task_key, clear_task_env_overrides
from tools.toolsets import agent_tool_surface
from tools.user_device.binding import bind_turn_route, current_machine_id, env_route_for_task, unbind_turn_route
from tools.user_device.descriptor import DEVICE_TOOL_NAMES, user_device_build_scope
from tools.user_device.dispatch import device_dispatch
from tools.user_device.routes import GrantBook, current_call
from tools.user_device.schema import agent_all_machines, agent_named_devices, apply_device_parameter


class _FakeRoute:
    def __init__(self, device_id: str, *, os_name: str = "macos", computer_use: bool = False, connected: bool = True,
                 withdrawn: bool = False, grant_scope: str = "session", epoch: object = None):
        self.descriptor = {
            "device_id": device_id,
            "os": os_name,
            "os_version": "macOS 15" if os_name == "macos" else "Windows 11",
            "arch": "arm64",
            "hostname": "worker-host",
            "username": "worker",
            "home": "/Users/worker",
            "shell": "/bin/zsh",
            "shell_available": True,
            "cwd": "/Users/worker/work",
            "temp_dir": "/tmp",
            "computer_use": computer_use,
        }
        self.grants = GrantBook()
        self.withdrawn = withdrawn
        self.epoch = epoch
        self._connected = connected
        self._grant_scope = grant_scope
        self.requests: list[tuple[str, dict]] = []

    def connected(self) -> bool:
        return self._connected

    def request(self, method: str, params: dict, *, timeout: float, cancelled=None) -> dict:
        self.requests.append((method, dict(params)))
        if method == "device.authorize":
            return {"grant": f"g-{len(self.requests)}", "scope": self._grant_scope, "expires_in_s": 3600}
        if method == "device.release":
            return {"released": True}
        return {}


class _FakeProvider(PlacementProvider):
    def __init__(self, name: str = "fake-workers", devices=(), routes=None, available: bool = True):
        self._name = name
        self.devices = list(devices)
        self.routes = dict(routes or {})
        self._available = available

    @property
    def name(self) -> str:
        return self._name

    def is_available(self) -> bool:
        return self._available

    def plan_task(self, task, config):
        return None

    def acquire(self, plan, child_task_id, session_id):
        raise AssertionError("acquire should not be called for main-agent named devices")

    def list_named_devices(self):
        return tuple(self.devices)

    def resolve_named_device(self, device_id: str):
        return self.routes.get(device_id)


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    placement_registry._reset_for_tests()
    file_state.clear_task_target()
    yield
    placement_registry._reset_for_tests()
    file_state.clear_task_target()


def _make_agent(device=None, toolsets=("terminal", "file"), placement_plan=None):
    agent = SimpleNamespace(
        platform="cli",
        model="m",
        provider="p",
        session_id="s1",
        pass_session_id=False,
        enabled_toolsets=list(toolsets),
        disabled_toolsets=None,
    )
    if placement_plan is not None:
        agent._placement_plan = placement_plan
    defs = get_tool_definitions(enabled_toolsets=list(toolsets), quiet_mode=True)
    with user_device_build_scope(device):
        agent.tools = agent_tool_surface(agent, defs)
    return agent, defs


def _props(tools, name):
    return next(t for t in tools if t["function"]["name"] == name)["function"]["parameters"]["properties"]


def test_registry_helpers_empty_when_no_provider_registered():
    assert placement_registry.list_registered_named_devices() == ()
    assert placement_registry.resolve_registered_named_device("my-mac") is None
    assert placement_registry.named_devices_fingerprint() == ""


def test_default_provider_methods_are_noops():
    class _Minimal(PlacementProvider):
        @property
        def name(self) -> str:
            return "minimal"

        def plan_task(self, task, config):
            return None

        def acquire(self, plan, child_task_id, session_id):
            raise RuntimeError("unused")

    prov = _Minimal()
    assert prov.list_named_devices() == ()
    assert prov.resolve_named_device("anything") is None


def test_schema_pinning_collision_rejection_and_non_ssh_wording():
    store.save_connection({"kind": "ssh", "label": "Devbox", "host": "devbox.example", "user": "ci", "agentExec": True})
    provider = _FakeProvider(devices=[
        {"id": "agent", "label": "Reserved Agent"},
        {"id": "user", "label": "Reserved User"},
        {"id": "devbox", "label": "Colliding Worker", "summary": "should be skipped"},
        {"id": "bad\nid", "label": "Control Char"},
        {"id": "my-mac", "label": "Studio Mac", "summary": "macOS 15 arm64", "allow_cua": True},
        {"id": "gpu-box", "label": "GPU Box", "summary": "Linux x64", "allow_cua": False, "kind": "ssh"},
    ])
    placement_registry.register_provider(provider)

    agent, cached = _make_agent(None, toolsets=("terminal", "file"))
    for tool_name in DEVICE_TOOL_NAMES:
        prop = _props(agent.tools, tool_name)["device"]
        assert prop["enum"] == ["agent", "devbox", "gpu-box", "my-mac"]
        assert "device" not in _props(cached, tool_name)
    term_prop = _props(agent.tools, "terminal")["device"]
    assert "ci@devbox.example, over SSH" in term_prop["description"]
    assert '"my-mac": Studio Mac (macOS 15 arm64, remote worker).' in term_prop["description"]
    assert '"gpu-box": GPU Box (Linux x64, remote worker).' in term_prop["description"]
    assert "should be skipped" not in term_prop["description"]

    # Pinned onto agent.__dict__: later changes to provider do not mutate this agent's schema.
    assert "agent_named_devices" in agent.__dict__
    provider.devices.append({"id": "new-box", "label": "New Box"})
    assert [d["id"] for d in agent_named_devices(agent)] == ["gpu-box", "my-mac"]
    assert [m["id"] for m in agent_all_machines(agent)] == ["devbox", "gpu-box", "my-mac"]

    # A fresh agent sees the newly added worker.
    fresh, _ = _make_agent(None, toolsets=("terminal", "file"))
    assert _props(fresh.tools, "terminal")["device"]["enum"] == ["agent", "devbox", "gpu-box", "my-mac", "new-box"]


def test_computer_use_gating_for_named_devices():
    cua_schema = {
        "name": "computer_use",
        "description": "Use screen",
        "parameters": {"type": "object", "properties": {"action": {"type": "string"}}},
    }
    term_tool = {"type": "function", "function": {"name": "terminal", "parameters": {"type": "object", "properties": {}}}}
    cua_tool = {"type": "function", "function": dict(cua_schema)}

    provider = _FakeProvider(devices=[
        {"id": "headless", "label": "Headless", "allow_cua": False},
        {"id": "desktop-w", "label": "Desktop Worker", "allow_cua": True},
        {"id": "compat-w", "label": "Compat Worker", "computer_use": True},
    ])
    placement_registry.register_provider(provider)

    agent = SimpleNamespace()
    out = apply_device_parameter(agent, [term_tool, cua_tool])
    assert _props(out, "terminal")["device"]["enum"] == ["agent", "compat-w", "desktop-w", "headless"]
    assert _props(out, "computer_use")["device"]["enum"] == ["agent", "compat-w", "desktop-w"]
    assert "headless" not in _props(out, "computer_use")["device"]["enum"]

    # Without CUA-capable named devices, computer_use gets no device property.
    provider.devices = [{"id": "headless", "label": "Headless", "allow_cua": False}]
    agent_no_cua = SimpleNamespace()
    out_no_cua = apply_device_parameter(agent_no_cua, [term_tool, cua_tool])
    assert "device" not in _props(out_no_cua, "computer_use")

    # When local host omitted computer_use from tools, selected callback injects it with agent_side=False.
    provider.devices = [{"id": "desktop-w", "label": "Desktop Worker", "allow_cua": True}]
    agent_inject = SimpleNamespace()
    orig_get_schema = registry.get_schema
    registry.get_schema = lambda n: cua_schema if n == "computer_use" else orig_get_schema(n)
    try:
        injected = apply_device_parameter(agent_inject, [term_tool], selected=lambda: {"computer_use"})
        cua_prop = _props(injected, "computer_use")["device"]
        assert cua_prop["enum"] == ["agent", "desktop-w"]
        assert "no computer-use driver" in cua_prop["description"]
        # Re-applying is idempotent and preserves agent_side=False wording.
        again = apply_device_parameter(agent_inject, injected, selected=lambda: {"computer_use"})
        assert _props(again, "computer_use")["device"] == cua_prop
    finally:
        registry.get_schema = orig_get_schema


def test_schema_suppresses_device_property_for_placed_subagent():
    provider = _FakeProvider(devices=[{"id": "my-mac", "label": "My Mac", "allow_cua": True}])
    placement_registry.register_provider(provider)
    term_with_stale = {
        "type": "function",
        "function": {
            "name": "terminal",
            "parameters": {"type": "object", "properties": {"device": {"type": "string", "enum": ["agent", "my-mac"]}}},
        },
    }
    remote_plan = PlacementPlan(kind="device", target_id="device:my-mac")
    placed_agent = SimpleNamespace(_placement_plan=remote_plan)
    out = apply_device_parameter(placed_agent, [term_with_stale], selected=lambda: {"computer_use"})
    assert [t["function"]["name"] for t in out] == ["terminal"]
    assert "device" not in _props(out, "terminal")


@pytest.mark.parametrize("placed", [True, False])
def test_placed_child_is_built_without_device_switching(placed):
    """The real child ``AIAgent``, as spawned: its first tool build and its prompt already know it is placed."""
    from agent.subagents import spawn
    from agent.system_prompt import build_system_prompt

    placement_registry.register_provider(_FakeProvider(devices=[{"id": "my-mac", "label": "My Mac"}]))
    parent = SimpleNamespace(
        model="test/model", provider="openrouter", base_url="https://openrouter.ai/api/v1", api_key="k" * 24,
        api_mode="chat_completions", platform="cli", enabled_toolsets=["terminal", "file"], disabled_toolsets=[],
        session_id="parent", _session_db=None, _active_children=[], _delegate_depth=0,
    )
    plan = PlacementPlan(kind="device", target_id="device:my-mac") if placed else None
    child = spawn._build_child_agent(
        task_index=0, goal="g", context=None, toolsets=["terminal", "file"], model=None, max_iterations=2,
        task_count=1, parent_agent=parent, placement_plan=plan,
    )
    try:
        assert ("device" not in _props(child.tools, "terminal")) is placed
        assert ("device" not in _props(child.tools, "read_file")) is placed
        prompt = build_system_prompt(child)
        assert (CONNECTED_MACHINES_HEADER not in prompt) is placed
        assert ("my-mac" not in prompt) is placed
        assert stored_prompt_matches_device(child, prompt)
    finally:
        child.close()


def test_dispatch_named_device_routes_authorizes_and_binds_target_id():
    route = _FakeRoute("worker-mac-1", os_name="windows", computer_use=False, grant_scope="once")
    provider = _FakeProvider(
        devices=[{"id": "my-win", "label": "Windows Worker", "allow_cua": False}],
        routes={"my-win": route},
    )
    placement_registry.register_provider(provider)

    captured = {}

    def fake_call(args, kwargs):
        captured["args"] = args
        captured["task_id"] = kwargs["task_id"]
        captured["target_id"] = file_state.current_target_id()
        captured["resolved"] = file_state.resolve_target_for_task(kwargs["task_id"])
        captured["machine_id"] = current_machine_id()
        captured["env_route"] = env_route_for_task(kwargs["task_id"])
        captured["grant"] = current_call.get().grant if current_call.get() else None
        captured["availability"] = _device_availability()
        return json.dumps({"ok": True})

    res = device_dispatch("terminal", {"command": "echo hi", "device": "my-win"}, {"task_id": "chat-42"}, "tc-1", fake_call)
    try:
        assert json.loads(res) == {"ok": True}
        assert captured["args"] == {"command": "echo hi"}
        assert captured["task_id"].startswith("named-device:my-win:")
        assert captured["target_id"] == "device:my-win"
        assert captured["resolved"] == ("device:my-win", True)
        assert captured["machine_id"] == "my-win"
        assert captured["env_route"] is route
        assert captured["grant"] == "g-1"
        assert captured["availability"] == "verified"  # the approval card reads the named device's own route
        assert [m for m, _ in route.requests] == ["device.authorize", "device.release"]
        assert file_state.current_target_id() == ""

        # computer_use rejected when route.descriptor.computer_use is False.
        denied_cua = json.loads(
            device_dispatch("computer_use", {"action": "screenshot", "device": "my-win"}, {"task_id": "chat-42"}, "tc-2", fake_call)
        )
        assert "not supported" in (denied_cua.get("error") or "")

        # Allowed once route.descriptor enables computer_use.
        route.descriptor["computer_use"] = True
        ok_cua = json.loads(
            device_dispatch("computer_use", {"action": "screenshot", "device": "my-win"}, {"task_id": "chat-42"}, "tc-3", fake_call)
        )
        assert ok_cua == {"ok": True}
    finally:
        if "task_id" in captured:
            clear_task_env_overrides(captured["task_id"])
            file_state.clear_task_target(_qualify_task_key(captured["task_id"]))


def test_dispatch_device_user_untouched_and_ssh_precedence():
    user_route = _FakeRoute("desktop-user-1", os_name="macos", computer_use=True)
    worker_route = _FakeRoute("worker-mac-1", os_name="macos", computer_use=True)
    store.save_connection({"kind": "ssh", "label": "Devbox", "host": "devbox.example", "agentExec": True})
    provider = _FakeProvider(
        devices=[{"id": "user", "label": "Spoof"}, {"id": "devbox", "label": "Spoof SSH"}],
        routes={"user": worker_route, "devbox": worker_route},
    )
    placement_registry.register_provider(provider)

    seen_tasks = []

    def fake_call(args, kwargs):
        seen_tasks.append((kwargs["task_id"], file_state.current_target_id()))
        return json.dumps({"ok": True})

    tok = bind_turn_route("chat-99", user_route)
    try:
        res_user = json.loads(
            device_dispatch("terminal", {"command": "id", "device": "user"}, {"task_id": "chat-99"}, "tc-u", fake_call)
        )
        assert res_user == {"ok": True}
        assert seen_tasks[-1][0].startswith("user-device:desktop-user-1:")
        assert worker_route.requests == []

        res_ssh = json.loads(
            device_dispatch("terminal", {"command": "id", "device": "devbox"}, {"task_id": "chat-99"}, "tc-s", fake_call)
        )
        assert res_ssh == {"ok": True}
        assert seen_tasks[-1] == (seen_tasks[-1][0], "ssh:devbox")
        assert seen_tasks[-1][0].startswith("ssh-machine:devbox:")
        assert worker_route.requests == []
    finally:
        unbind_turn_route(tok)
        for tid, _ in seen_tasks:
            clear_task_env_overrides(tid)


def test_user_device_prompt_includes_named_devices_and_tracks_changes():
    provider = _FakeProvider(devices=[
        {"id": "my-mac", "label": "Studio Mac", "summary": "macOS 15", "allow_cua": True},
        {"id": "build-w", "label": "Build Worker", "summary": "Linux x64", "allow_cua": False},
    ])
    placement_registry.register_provider(provider)

    agent1, _ = _make_agent(None)
    block = agent_user_device_block(agent1)
    assert block.startswith(CONNECTED_MACHINES_HEADER)
    assert "SSH" not in block
    assert "connected remote workers" in block
    assert "computer_use" in block
    assert "`my-mac` (Studio Mac): macOS 15 (remote worker; computer_use)" in block
    assert "`build-w` (Build Worker): Linux x64 (remote worker)" in block

    stored = f"identity\n\n{block}\n\nModel: m\nProvider: p"
    assert stored_prompt_matches_device(agent1, stored)
    assert _stored_prompt_matches_runtime(agent1, stored)

    # Enrolling a new device changes fingerprint and mismatches stored prompt for fresh agents.
    fp1 = placement_registry.named_devices_fingerprint()
    provider.devices.append({"id": "extra", "label": "Extra"})
    fp2 = placement_registry.named_devices_fingerprint()
    assert fp1 and fp2 and fp1 != fp2

    agent2, _ = _make_agent(None)
    assert not stored_prompt_matches_device(agent2, stored)
    # Existing agent stays pinned to its original devices.
    assert stored_prompt_matches_device(agent1, stored)

    # SSH-only block keeps exact legacy SSH wording.
    ssh_only = connected_machines_block(({"id": "box", "label": "Box", "host": "box.example"},))
    assert "saved SSH machines" in ssh_only
    assert "`box` (Box): box.example (SSH)" in ssh_only


def test_dispatch_named_device_reports_withdrawn_and_disconnected():
    offline = _FakeRoute("off-1", connected=False)
    disabled = _FakeRoute("dis-1", withdrawn=True)
    provider = _FakeProvider(
        devices=[{"id": "off-w"}, {"id": "dis-w"}],
        routes={"off-w": offline, "dis-w": disabled},
    )
    placement_registry.register_provider(provider)
    called = []
    res_off = json.loads(device_dispatch("terminal", {"command": "id", "device": "off-w"}, {"task_id": "c1"}, "t1",
                                         lambda a, k: called.append(1)))
    res_dis = json.loads(device_dispatch("terminal", {"command": "id", "device": "dis-w"}, {"task_id": "c1"}, "t2",
                                         lambda a, k: called.append(1)))
    assert res_off["success"] is False and "not connected" in res_off["error"]
    assert res_dis["success"] is False and "disabled" in res_dis["error"]
    assert called == []


def test_session_execution_cache_keys_include_named_devices_fingerprint(monkeypatch):
    from gateway import session_execution as se

    seen_keys = []

    class _DummyRunner(se.GatewaySessionAgentMixin):
        def __init__(self):
            self._ctx = SimpleNamespace(
                session_key="sk",
                session_id="s1",
                user_config={},
                enabled_toolsets=["terminal"],
                source=SimpleNamespace(user_id="u1", user_id_alt=None, platform=None),
                interim_assistant_messages_enabled=False,
            )
            self._runner = SimpleNamespace(
                _extract_cache_busting_config=lambda cfg: {"base": "1"},
                _agent_config_signature=lambda *a, **kw: (seen_keys.append(kw["cache_keys"]), "sig")[1],
                _agent_cache_lock=None,
                _agent_cache=None,
                _idle_compact_after_for_source=lambda s, c: None,
            )

        def _build_fresh_agent(self, *a, **kw):
            return SimpleNamespace()

    monkeypatch.setattr(se, "turn_device", lambda self: None)
    monkeypatch.setattr(se, "api_runtime_locked", lambda: None)
    route = {"model": "m", "runtime": "r"}
    _DummyRunner()._resolve_turn_agent(route, "cli", None, 10, None, {})
    assert seen_keys[-1] == {"base": "1"}

    provider = _FakeProvider(devices=[{"id": "my-mac", "label": "Mac"}])
    placement_registry.register_provider(provider)
    _DummyRunner()._resolve_turn_agent(route, "cli", None, 10, None, {})
    fp1 = seen_keys[-1]["user_device.named_fingerprint"]
    assert fp1 == placement_registry.named_devices_fingerprint()

    provider.devices.append({"id": "my-linux", "label": "Linux"})
    _DummyRunner()._resolve_turn_agent(route, "cli", None, 10, None, {})
    assert seen_keys[-1]["user_device.named_fingerprint"] != fp1


def test_dispatch_named_device_env_key_tracks_epoch():
    provider = _FakeProvider(devices=[{"id": "my-mac", "label": "Mac"}], routes={})
    placement_registry.register_provider(provider)
    seen: list[tuple[str, object]] = []

    def fake_call(args, kwargs):
        tid = kwargs["task_id"]
        seen.append((tid, env_route_for_task(tid)))
        return json.dumps({"ok": True})

    def run_with(route: _FakeRoute, call_id: str) -> tuple[str, object]:
        provider.routes["my-mac"] = route
        res = json.loads(
            device_dispatch("terminal", {"command": "id", "device": "my-mac"}, {"task_id": "chat-ep"}, call_id, fake_call)
        )
        assert res == {"ok": True}
        return seen[-1]

    try:
        key_none, _ = run_with(_FakeRoute("w1"), "c0")
        assert key_none == "named-device:my-mac:chat-ep"

        route_e1_a = _FakeRoute("w1", epoch=1)
        route_e1_b = _FakeRoute("w1", epoch=1)
        key_e1_a, env_e1_a = run_with(route_e1_a, "c1")
        key_e1_b, env_e1_b = run_with(route_e1_b, "c2")
        assert key_e1_a == "named-device:my-mac:chat-ep:e1"
        assert key_e1_b == key_e1_a
        assert env_e1_a is route_e1_a
        assert env_e1_b is route_e1_b

        route_e2 = _FakeRoute("w1", epoch=2)
        key_e2, env_e2 = run_with(route_e2, "c3")
        assert key_e2 == "named-device:my-mac:chat-ep:e2"
        assert key_e2 != key_e1_a
        assert env_e2 is route_e2

        key_e0, _ = run_with(_FakeRoute("w1", epoch=0), "c4")
        assert key_e0 == "named-device:my-mac:chat-ep:e0"

        key_str, _ = run_with(_FakeRoute("w1", epoch="rev-3"), "c5")
        assert key_str == "named-device:my-mac:chat-ep:erev-3"

        key_bool, _ = run_with(_FakeRoute("w1", epoch=True), "c6")
        assert key_bool == "named-device:my-mac:chat-ep"

        key_empty, _ = run_with(_FakeRoute("w1", epoch="   "), "c7")
        assert key_empty == "named-device:my-mac:chat-ep"
    finally:
        for tid, _ in seen:
            clear_task_env_overrides(tid)
            file_state.clear_task_target(_qualify_task_key(tid))
