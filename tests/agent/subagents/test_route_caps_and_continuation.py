"""A route's toolset cap is judged by the tools the child will really get, and a continued child keeps the
role and standing brief it was first built with."""

from types import SimpleNamespace

import pytest

import agent.subagents.config as dtc


@pytest.fixture
def depth_two(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(dtc, "_load_config", lambda: {"max_spawn_depth": 2})


def test_route_cap_check_matches_the_child_it_would_build(depth_two, monkeypatch):
    from agent.subagents.toolsets import narrow_caps, route_cap_error
    parent = SimpleNamespace(enabled_toolsets=["file", "delegation", "image_gen"], disabled_toolsets=[],
                             _delegate_depth=0)
    assert route_cap_error(parent, ["delegation"]) is None  # depth allows an orchestrator: it gets delegate_task
    monkeypatch.setattr(dtc, "_load_config", lambda: {"max_spawn_depth": 1})
    assert route_cap_error(parent, ["delegation"]) is not None  # a leaf would get nothing
    monkeypatch.delenv("FAL_KEY", raising=False)
    assert route_cap_error(parent, ["image_gen"]) is not None  # named, but no image backend is set up
    assert route_cap_error(parent, ["file"]) is None
    assert narrow_caps(["coding"], ["file"]) == ["file"] and narrow_caps(["file"], ["coding"]) == ["file"]
    assert narrow_caps(["web"], ["file"]) == [] and narrow_caps(None, ["file"]) == ["file"]


def test_a_route_cap_is_the_whole_tool_list_without_parent_mcp(depth_two):
    """inherit_mcp_toolsets widens a model's own toolset pick, never a route's (or role's) cap: the route author wrote
    every toolset the worker may reach. Naming the MCP toolset on the route still grants it."""
    from run_agent import AIAgent
    from agent.subagents import spawn
    parent = AIAgent(session_id="p", api_key="k", base_url="https://openrouter.ai/api/v1", provider="openrouter",
                     api_mode="chat_completions", model="anthropic/claude-sonnet-4.6", platform="cli",
                     quiet_mode=True, skip_context_files=True, skip_memory=True, save_trajectories=False,
                     enabled_toolsets=["file", "web", "mcp-notes"])
    build = dict(task_index=0, goal="check the notes", context=None, model=None, max_iterations=4, task_count=1,
                 parent_agent=parent, toolsets=None)
    capped = spawn._build_child_agent(route_toolsets=["file"], **build)
    named = spawn._build_child_agent(route_toolsets=["file", "mcp-notes"], **build)
    uncapped = spawn._build_child_agent(route_toolsets=None, **build)
    try:
        assert capped._delegate_resume["toolsets"] == ["file"]
        assert "mcp-notes" in named._delegate_resume["toolsets"]
        assert "mcp-notes" in uncapped._delegate_resume["toolsets"]
    finally:
        for agent in (capped, named, uncapped, parent):
            agent.close()


def test_a_continued_capped_child_stays_a_leaf_and_keeps_its_first_brief(depth_two, monkeypatch):
    from run_agent import AIAgent
    from agent.subagents import continuation, resumable, routes, spawn
    parent = AIAgent(session_id="p", api_key="k", base_url="https://openrouter.ai/api/v1", provider="openrouter",
                     api_mode="chat_completions", model="anthropic/claude-sonnet-4.6", platform="cli",
                     quiet_mode=True, skip_context_files=True, skip_memory=True, save_trajectories=False,
                     enabled_toolsets=["file", "delegation"])
    build = dict(task_index=0, goal="check the notes", context=None, model=None, max_iterations=4, task_count=1,
                 parent_agent=parent, route_toolsets=["file"], route_instructions="Brief v1.")
    fresh = spawn._build_child_agent(toolsets=None, **build)
    # action='continue' rebuilds with the child's saved toolsets: it must not turn the capped leaf into a delegator.
    continued = spawn._build_child_agent(toolsets=list(fresh._delegate_resume["toolsets"]), **build)
    try:
        for child in (fresh, continued):
            assert "delegate_task" not in child.valid_tool_names
            assert "Brief v1." in child.ephemeral_system_prompt
        fresh._delegate_resume["route"] = SimpleNamespace(request={"option": "checker"})
        record = resumable._spec(fresh)
        assert record["instructions"] == "Brief v1." and record["route_toolsets"] == ["file"]
        # After a restart the route re-resolves against an edited, re-approved role: the transcript keeps v1.
        edited = routes.TaskRoute({"model": "m"}, {}, instructions="Brief v2.", toolsets=["file", "web"])
        monkeypatch.setattr(routes, "resolve_task_routes", lambda *a, **k: ([edited], None))
        spec, err = continuation._durable_spec("sa-0", record, parent)
        assert err is None and spec["route"].instructions == "Brief v1." and spec["route"].toolsets == ["file"]
    finally:
        for agent in (fresh, continued, parent):
            agent.close()
