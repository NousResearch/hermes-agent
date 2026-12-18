"""Operator-authored agents narrow core's child surface without changing the parent or model schema."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tests.tools import test_delegation_profile_route
from tests.agent.subagents.test_delegation_route_fields import _Backend, _construct, _parent, _spawn

two_profiles = test_delegation_profile_route.two_profiles


def _construct_agent(**kwargs):
    child = _construct(**kwargs)
    for key in ("enabled_toolsets", "disabled_toolsets", "max_iterations", "ephemeral_system_prompt"):
        setattr(child, key, kwargs[key])
    return child


@pytest.fixture
def parent():
    agent = _parent()
    agent.enabled_toolsets, agent.disabled_toolsets = ["terminal", "file"], ["web"]
    agent.cwd = agent.terminal_cwd = agent._subdirectory_hints = None
    agent._cached_system_prompt = "Parent prompt must stay byte-stable."
    return agent


def _run(routes, parent, **kwargs):
    with patch("agent.subagents.spawn._resolve_workspace_hint", return_value=None):
        return _spawn(routes, parent=parent, construct=_construct_agent, **kwargs)


def test_route_instructions_are_child_only_and_report_never_contains_the_text(parent):
    from agent.subagents.child_run import _fabricated_entry

    text = "Inspect the patch and return concrete defects."
    _, (built, plain), (child, sibling) = _run([{"instructions": text}, {}], parent)
    assert text in built["ephemeral_system_prompt"] and text not in plain["ephemeral_system_prompt"]
    assert parent._cached_system_prompt == "Parent prompt must stay byte-stable."
    route = _fabricated_entry(0, "error", "stopped", child)["route"]
    assert route["instructions"] is True and text not in json.dumps(route)
    assert "instructions" not in _fabricated_entry(1, "error", "stopped", sibling)["route"]


@pytest.mark.parametrize("requested, expected", [(["file", "web"], ["file"]), ([], [])])
def test_route_toolsets_only_narrow_after_core_role_and_mcp_resolution(parent, requested, expected):
    from agent.subagents.child_run import _route_report

    parent.enabled_toolsets.append("mcp-probe")
    with patch("agent.subagents.spawn._get_orchestrator_enabled", return_value=True):
        _, (built,), (child,) = _run([{"toolsets": requested}], parent)
    assert built["enabled_toolsets"] == expected
    assert "web" in built["disabled_toolsets"]
    assert _route_report(child)["toolsets"] == expected
    assert parent.enabled_toolsets == ["terminal", "file", "mcp-probe"]


def test_route_can_narrow_a_composite_but_cannot_restore_parent_disabled_tools(parent):
    from tools.toolsets import _select_tool_names

    parent.enabled_toolsets, parent.disabled_toolsets = ["hermes-cli"], ["terminal"]
    _, (built,), _ = _run([{"toolsets": ["file", "terminal"]}], parent)
    assert built["enabled_toolsets"] == ["file", "terminal"]
    names = _select_tool_names(built["enabled_toolsets"], built["disabled_toolsets"], quiet_mode=True)
    assert "read_file" in names and "terminal" not in names and "delegate_task" not in names


@pytest.mark.parametrize("cfg, requested, effective", [({"max_iterations": 7}, 3, 3), ({"max_iterations": 7}, 1000, 7), ({}, 5, 5)])
def test_route_iteration_limit_is_capped_and_reported_with_its_effective_value(parent, cfg, requested, effective):
    from agent.subagents.child_run import _route_report

    _, (built,), (child,) = _run([{"max_iterations": requested}], parent, cfg=cfg)
    assert built["max_iterations"] == effective
    assert _route_report(child)["max_iterations"] == effective


def test_route_without_agent_keys_keeps_the_default_prompt_and_toolsets(parent):
    from agent.delegation_registry import get_active_provider
    from agent.subagents.child_run import _route_report
    from agent.subagents.progress import _build_child_system_prompt
    from agent.subagents.toolsets import _resolve_child_toolsets

    _, (built,), (child,) = _run([None], parent, provider=get_active_provider({}))
    assert built["ephemeral_system_prompt"] == _build_child_system_prompt(role=child._delegate_role)
    assert (built["enabled_toolsets"], built["disabled_toolsets"]) == _resolve_child_toolsets(
        parent, None, child._delegate_role)
    assert _route_report(child) is None


def test_profile_route_adds_instructions_on_top_of_its_soul_and_narrows_tools(two_profiles, parent):
    from agent.subagents.child_run import _route_report
    from agent.subagents.routes import child_profile_scope
    from agent.system_prompt import _identity_parts

    _, coder = two_profiles
    text = "Review code only; do not implement changes."
    _, (built,), (child,) = _run([{"profile": "coder", "instructions": text,
                                   "toolsets": ["file", "web"], "max_iterations": 100}], parent,
                                cfg={"max_iterations": 5})
    assert built["load_soul_identity"] is True and child._delegate_profile_home == coder
    with child_profile_scope(child):
        identity, loaded = _identity_parts(SimpleNamespace(load_soul_identity=True, skip_context_files=True), None)
    assert loaded and "I am the coder profile." in "\n".join(identity)
    assert text in built["ephemeral_system_prompt"]
    assert built["enabled_toolsets"] == ["file"] and built["max_iterations"] == 5
    report = _route_report(child)
    assert (report["instructions"], report["toolsets"], report["max_iterations"]) == (True, ["file"], 5)
    assert text not in json.dumps(report)


def test_operator_agent_keys_cannot_be_declared_or_supplied_by_the_model(parent):
    from agent.delegation_provider import RESERVED_TASK_PARAMETERS
    from agent.subagents.spawn import delegate_task
    from hermes_cli.config import TURN_LIMIT_UNLIMITED
    from tools.delegate_task_tool import DELEGATE_TASK_SCHEMA, _build_dynamic_schema_overrides

    keys = {"instructions", "toolsets", "max_iterations"}

    class EchoBackend(_Backend):
        def task_parameters(self, config):
            return {name: {"type": "string"} for name in keys}

        def route_task(self, task, config):
            assert keys.isdisjoint(task)
            return {key: task[key] for key in keys if key in task}

    with (
        patch("agent.subagents.config._load_config", return_value={}),
        patch("agent.subagents.routes._active_provider", return_value=EchoBackend([])),
        patch("agent.subagents.spawn._run_batch", return_value='{"status": "built"}'),
        patch("agent.subagents.spawn._resolve_workspace_hint", return_value=None),
        patch("run_agent.AIAgent", side_effect=_construct_agent) as agent,
    ):
        schema = _build_dynamic_schema_overrides()["parameters"]["properties"]
        assert keys <= RESERVED_TASK_PARAMETERS
        assert keys.isdisjoint(schema) and keys.isdisjoint(schema["tasks"]["items"]["properties"])
        assert keys.isdisjoint(DELEGATE_TASK_SCHEMA["parameters"]["properties"])
        result = json.loads(delegate_task(tasks=[{"goal": "Inspect the patch", "instructions": "injected",
                                                 "toolsets": ["web"], "max_iterations": 999}], parent_agent=parent))
    assert result == {"status": "built"}
    built = agent.call_args.kwargs
    assert "injected" not in built["ephemeral_system_prompt"]
    assert built["enabled_toolsets"] == ["terminal", "file"] and built["max_iterations"] == TURN_LIMIT_UNLIMITED


@pytest.mark.parametrize("route", [{"instructions": 4}, {"toolsets": "file"}, {"toolsets": [4]},
                                   {"max_iterations": True}, {"max_iterations": "3"}, {"max_iterations": 0}])
def test_malformed_agent_settings_refuse_only_their_task(parent, route):
    result, built, _ = _run([route, {}], parent)
    assert len(built) == 1 and result["refused"][0]["task_index"] == 0


def test_orchestrator_route_that_narrows_out_delegation_degrades_to_leaf(parent):
    with patch("agent.subagents.spawn._get_max_spawn_depth", return_value=2), \
            patch("agent.subagents.spawn._get_orchestrator_enabled", return_value=True):
        _, (narrowed, kept), (leaf_child, orch_child) = _run(
            [{"toolsets": ["file"]}, {"toolsets": ["file", "delegation"]}], parent)
    assert leaf_child._delegate_role == "leaf" and "Orchestrator Role" not in narrowed["ephemeral_system_prompt"]
    assert orch_child._delegate_role == "orchestrator" and "Orchestrator Role" in kept["ephemeral_system_prompt"]


def test_profile_route_resolves_once_when_siblings_differ_only_in_agent_options(two_profiles, parent):
    from agent.subagents.routes import _route_to_task_route
    from hermes_cli import runtime_provider

    cache = {}
    with patch.object(runtime_provider, "resolve_runtime_provider", wraps=runtime_provider.resolve_runtime_provider) as rp:
        one = _route_to_task_route({"profile": "coder", "instructions": "Review A", "toolsets": ["file"],
                                    "max_iterations": 3}, parent, cache)
        two = _route_to_task_route({"profile": "coder", "instructions": "Review B", "toolsets": ["terminal"],
                                    "max_iterations": 8}, parent, cache)
    assert rp.call_count == 1
    assert (one.instructions, one.toolsets, one.max_iterations) == ("Review A", ["file"], 3)
    assert (two.instructions, two.toolsets, two.max_iterations) == ("Review B", ["terminal"], 8)


@pytest.mark.parametrize("toolsets, expected", [(["file", "web"], ["file"]), ([], [])])
@pytest.mark.parametrize("durable", [False, True], ids=["in-process", "after-restart"])
def test_route_agent_options_survive_action_continue(toolsets, expected, durable):
    """Narrowed toolsets (including empty), instructions and max_iterations survive action='continue',
    both in-process and when rebuilt from the durable state.db record after a restart."""
    from agent.delegation_provider import DelegationProvider
    from agent.subagents.registry import _recent_subagents
    from agent.subagents.spawn import delegate_task
    from tests.tools.test_delegate_continue import _ScriptedModel, _completion, _parent as _continue_parent

    class _RoleBackend(DelegationProvider):
        @property
        def name(self):
            return "roles"

        def task_parameters(self, config):
            return {"role_name": {"type": "string", "enum": ["reviewer"]}}

        def route_task(self, task, config):
            assert task.get("role_name") == "reviewer"
            return {"instructions": "Review only; never edit.", "toolsets": list(toolsets),
                    "max_iterations": 5, "label": "reviewer"}

    model = _ScriptedModel()
    parent = _continue_parent()
    parent.enabled_toolsets, parent.disabled_toolsets = ["terminal", "file", "mcp-probe"], ["web"]
    parent.cwd = parent.terminal_cwd = parent._subdirectory_hints = None
    backend = _RoleBackend()

    with (
        patch("agent.subagents.config._load_config", return_value={"max_iterations": 20}),
        patch("agent.subagents.routes._active_provider", return_value=backend),
        patch("agent.subagents.spawn._resolve_workspace_hint", return_value=None),
        patch("run_agent.AIAgent", side_effect=model),
    ):
        spawned = json.loads(delegate_task(
            tasks=[{"goal": "audit parser", "context": "repo at /src", "role_name": "reviewer"}],
            background=True, parent_agent=parent,
        ))
        assert spawned["status"] == "dispatched", spawned
        _completion(spawned["delegation_id"])
        sid = spawned["subagent_ids"][0]
        if durable:
            _recent_subagents.pop(sid, None)
        # Even if the parent gains a toolset before continue, an empty-toolset child must not widen.
        parent.enabled_toolsets.append("web")
        continued = json.loads(delegate_task(
            action="continue", subagent_id=sid, message="now check edge cases",
            background=True, parent_agent=parent,
        ))
        assert continued["status"] == "dispatched", continued
        _completion(continued["delegation_id"])

    first, again = model.builds
    assert first["enabled_toolsets"] == expected and again["enabled_toolsets"] == expected
    assert first["max_iterations"] == 5 and again["max_iterations"] == 5
    assert "Review only; never edit." in first["ephemeral_system_prompt"]
    assert again["ephemeral_system_prompt"] == first["ephemeral_system_prompt"]
    assert again["session_id"] == model.turns[0]["session_id"]


def test_narrowed_route_siblings_share_prefix_and_cache_scope_with_smaller_tools():
    """Real AIAgent children on the same narrowed route send byte-identical system prompt (with
    ROUTE INSTRUCTIONS) and narrowed tools[], share one prompt-cache scope, keep context in the
    first user turn, and send strictly fewer tools than full-toolset children."""
    from agent.chat_completion_helpers import _build_api_kwargs_for_mode
    from agent.subagents.progress import child_task_message
    from agent.subagents.spawn import delegate_task
    from run_agent import AIAgent

    route_cfg = {"provider": "openai-codex", "base_url": "https://chatgpt.com/backend-api/codex",
                 "api_key": "fake", "api_mode": "codex_responses", "model": "gpt-5.4"}
    parent = AIAgent(**route_cfg, session_id="parent-narrow", quiet_mode=True, platform="cli",
                     skip_memory=True, enabled_toolsets=["hermes-cli"])
    parent.cwd = parent.terminal_cwd = parent._subdirectory_hints = None

    def first_request(child, goal, context):
        sys_prompt = child._build_system_prompt()
        if child.ephemeral_system_prompt:
            sys_prompt = (sys_prompt + "\n\n" + child.ephemeral_system_prompt).strip()
        messages = [{"role": "system", "content": sys_prompt},
                    {"role": "user", "content": child_task_message(goal, context)}]
        return _build_api_kwargs_for_mode(child, messages)

    captured = []

    def capture_batch(batch, background):
        for _i, task, child in batch.children:
            captured.append(first_request(child, task["goal"], task.get("context")))
            child.close()
        return json.dumps({"status": "captured"})

    instructions = "Review the diff carefully and report defects only."
    routes = [{"toolsets": ["file"], "instructions": instructions},
              {"toolsets": ["file"], "instructions": instructions},
              {}]
    try:
        with (
            patch("agent.subagents.config._load_config", return_value={}),
            patch("agent.subagents.routes._active_provider", return_value=_Backend(routes)),
            patch("agent.subagents.spawn._resolve_workspace_hint", return_value=None),
            patch("agent.subagents.spawn._run_batch", side_effect=capture_batch),
        ):
            delegate_task(tasks=[
                {"goal": "check alpha.py", "context": "Audit A"},
                {"goal": "check beta.py", "context": "Audit B"},
                {"goal": "check gamma.py", "context": "Audit C"},
            ], parent_agent=parent)
        parent_req = _build_api_kwargs_for_mode(parent, [{"role": "system", "content": "sys"},
                                                         {"role": "user", "content": "go"}])
    finally:
        parent.close()

    narrow_a, narrow_b, full_c = captured
    assert narrow_a["instructions"] == narrow_b["instructions"]
    assert instructions in narrow_a["instructions"]
    assert "Audit A" not in narrow_a["instructions"] and "Audit B" not in narrow_b["instructions"]
    assert narrow_a["tools"] == narrow_b["tools"]
    assert 0 < len(narrow_a["tools"]) < len(full_c["tools"])
    assert len(json.dumps(narrow_a["tools"])) < len(json.dumps(full_c["tools"]))
    assert narrow_a["prompt_cache_key"] == narrow_b["prompt_cache_key"] != parent_req["prompt_cache_key"]
    assert narrow_a["extra_headers"]["session_id"] == narrow_b["extra_headers"]["session_id"] != "parent-narrow"


def test_prefix_cache_gate_follows_same_narrowed_toolsets_and_skips_different_toolsets():
    from agent.subagents.prefix_gate import PrefixCacheGate

    def child(toolsets):
        return SimpleNamespace(provider="anthropic", base_url="https://api.anthropic.com", model="claude",
                               api_mode="anthropic_messages", _use_prompt_caching=True, enabled_toolsets=toolsets)

    leader, same_route, other_route = child(["file"]), child(["file"]), child(["terminal", "file"])
    gate = PrefixCacheGate.for_children([(0, {}, leader), (1, {}, same_route), (2, {}, other_route)], max_wait_s=10)
    assert gate is not None
    assert gate.follows(same_route) is True
    assert gate.follows(other_route) is False


def test_default_backend_and_dict_config_fallback_ignore_global_delegation_max_iterations(parent):
    """``delegation.max_iterations`` (including 'unlimited') is a global lifecycle setting, never a
    per-route override: default keeps _route_report None and a backend returning dict(config) is not refused."""
    from agent.delegation_registry import get_active_provider
    from agent.subagents.child_run import _route_report
    from hermes_cli.config import TURN_LIMIT_UNLIMITED

    for cfg_val, expected in [("unlimited", TURN_LIMIT_UNLIMITED), (7, 7)]:
        cfg = {"max_iterations": cfg_val, "instructions": "ignored", "toolsets": ["file"]}
        result, (built,), (child,) = _run([None], parent, cfg=cfg, provider=get_active_provider({}))
        assert result == {"status": "built"}
        assert built["max_iterations"] == expected
        assert "ignored" not in built["ephemeral_system_prompt"]
        assert built["enabled_toolsets"] == ["terminal", "file"]
        assert _route_report(child) is None

    result, (built,), _ = _run([None], parent, cfg={"max_iterations": "unlimited"})
    assert result == {"status": "built"} and built["max_iterations"] == TURN_LIMIT_UNLIMITED

