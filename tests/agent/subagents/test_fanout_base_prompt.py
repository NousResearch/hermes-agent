"""Siblings of one fan-out share the base system prompt they would each have built, and nothing more."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.subagents import spawn


def _parent(workspace, *, depth=0):
    parent = MagicMock()
    parent.base_url, parent.api_key, parent.provider = "https://openrouter.ai/api/v1", "parent-key", "openrouter"
    parent.api_mode, parent.model, parent.platform = "chat_completions", "parent-model", "cli"
    parent.providers_allowed = parent.providers_ignored = parent.providers_order = parent.provider_sort = None
    parent._session_db, parent._delegate_depth, parent._active_children = None, depth, []
    parent._active_children_lock = threading.Lock()
    parent._print_fn = parent.tool_progress_callback = parent.thinking_callback = None
    parent.enabled_toolsets = ["file", "terminal", "delegation"]
    parent.disabled_toolsets = None
    parent._subdirectory_hints = SimpleNamespace(working_dir=str(workspace))
    return parent


def _route(**over):
    return SimpleNamespace(**{
        "error": None, "routing_cfg": {}, "reasoning_effort": None, "profile_home": None, "report": lambda: None,
        "creds": {"provider": None, "base_url": None, "api_key": None, "api_mode": None, "model": "m"}, **over})


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "AGENTS.md").write_text("# Rules\nAlways run the linter.\n", encoding="utf-8")
    monkeypatch.setattr(spawn, "pin_child_service_tier", lambda child, creds: None)
    return root


@pytest.fixture
def builds(monkeypatch):
    """The inputs of every real base-prompt build."""
    seen, real = [], spawn._build_child_system_prompt
    monkeypatch.setattr(spawn, "_build_child_system_prompt", lambda **kw: seen.append(kw) or real(**kw))
    return seen


def _prompts(parent, routes, *, rebuild=None):
    prompts = []

    def construct(**kwargs):
        prompts.append(kwargs["ephemeral_system_prompt"])
        return MagicMock(session_id=f"child-{len(prompts)}")

    with patch("run_agent.AIAgent", side_effect=construct):
        _, error = spawn._build_children(
            [{"goal": f"task {i}"} for i in range(len(routes))], [None] * len(routes), routes, top_role="leaf",
            max_iterations=5, parent_agent=parent, live_deleg_id=None, live_writers=[], rebuild=rebuild)
    assert error is None
    return prompts


def _alone(parent, routes, *, rebuild=None):
    """Each child's prompt when it is the only one of its fan-out: nothing is shared."""
    return [_prompts(parent, [r], rebuild=[rebuild[i]] if rebuild else None)[0] for i, r in enumerate(routes)]


def test_identical_siblings_build_the_base_prompt_once_and_get_the_same_bytes(workspace, builds):
    parent, routes = _parent(workspace), [_route() for _ in range(15)]
    prompts = _prompts(parent, routes)
    assert len(builds) == 1
    assert prompts == _alone(parent, routes)
    assert "Always run the linter." in prompts[0] and str(workspace) in prompts[0]


def test_siblings_with_different_options_keep_their_own_prompts(workspace, builds, monkeypatch):
    """A toolset cap without delegation makes a leaf beside orchestrators; standing instructions are per route."""
    monkeypatch.setattr(spawn, "_get_max_spawn_depth", lambda: 3)
    monkeypatch.setattr(spawn, "_get_orchestrator_enabled", lambda: True)
    routes = [_route(), _route(toolsets=["file"]), _route(instructions="Reply in French."), _route(toolsets=["file"]),
              _route()]
    parent = _parent(workspace)
    prompts = _prompts(parent, routes)
    assert {kw["role"] for kw in builds} == {"orchestrator", "leaf"} and len(builds) == 2
    assert prompts == _alone(parent, routes)
    orchestrator, leaf, french, leaf_again, last = prompts
    assert leaf == leaf_again != orchestrator == last
    assert french == orchestrator + "\n\nSTANDING INSTRUCTIONS FOR THIS SUBAGENT:\nReply in French."


def test_continued_siblings_with_their_own_saved_toolsets_keep_their_roles(workspace, builds, monkeypatch):
    monkeypatch.setattr(spawn, "_get_max_spawn_depth", lambda: 3)
    monkeypatch.setattr(spawn, "_get_orchestrator_enabled", lambda: True)
    parent, routes = _parent(workspace), [_route(), _route()]
    rebuild = [{"toolsets": ["file"]}, {"toolsets": ["file", "delegation"]}]
    prompts = _prompts(parent, routes, rebuild=rebuild)
    assert prompts[0] != prompts[1]
    assert prompts == _alone(parent, routes, rebuild=rebuild)


def test_every_input_of_the_base_prompt_separates_siblings(workspace, builds, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "AGENTS.md").write_text("Other rules.\n", encoding="utf-8")
    base = {"workspace_path": str(workspace), "role": "orchestrator", "max_spawn_depth": 4, "child_depth": 1}
    variants = [base, {**base, "workspace_path": str(other)}, {**base, "workspace_path": None}, {**base, "role": "leaf"},
                {**base, "max_spawn_depth": 5}, {**base, "child_depth": 2}]
    shared: dict = {}
    got = [spawn._base_system_prompt(shared, **kw) for kw in (*variants, *variants)]
    assert got == [spawn._base_system_prompt(None, **kw) for kw in (*variants, *variants)]
    assert len(set(got)) == len(variants) == len(shared)


def test_the_next_fan_out_reads_the_context_files_again(workspace, builds):
    parent = _parent(workspace)
    before = _prompts(parent, [_route(), _route()])
    (workspace / "AGENTS.md").write_text("# Rules\nNever run the linter.\n", encoding="utf-8")
    after = _prompts(parent, [_route(), _route()])
    assert "Never run the linter." in after[0] and "Never run the linter." not in before[0]
    assert len(builds) == 2


def test_a_fan_out_into_a_workspace_without_context_files_warns_once(tmp_path, monkeypatch, caplog):
    """Ten identical siblings share one base-prompt build, so the missing-context diagnostic is one
    line for the whole fan-out -- the diagnostic rides the shared build, it is not per child."""
    from agent.subagents import progress

    monkeypatch.setattr(progress, "_WARNED_MISSING_PROJECT_CONTEXT", OrderedDict())
    empty = tmp_path / "empty-repo"
    empty.mkdir()
    parent, routes = _parent(empty), [_route() for _ in range(10)]
    with caplog.at_level(logging.WARNING, logger="agent.subagents.spawn"):
        prompts = _prompts(parent, routes)
    assert "Project Context" not in prompts[0]
    lines = [r.getMessage() for r in caplog.records if "no project context files were loaded" in r.getMessage()]
    assert len(lines) == 1, lines
    assert str(empty) in lines[0]
