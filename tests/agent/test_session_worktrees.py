"""The checkouts a conversation's lanes work in are listed under the conversation, children included.

Real AIAgents (a parent and a ``_build_child_agent`` child) on a real store in a temp HERMES_HOME, real
terminal commands through tool dispatch in a real git repo with a linked worktree, each result committed
through the executor's own ``_commit_tool_result``, then read back over ``session.worktrees``'s projection.
"""

import json
import subprocess
from types import SimpleNamespace

import pytest

from tests.tools._child_env_fixtures import child_env  # the fixture, taken by name below


def _git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True,
                   encoding="utf-8", stdin=subprocess.DEVNULL)


def _run_tool(agent, task_id, name, args):
    """One tool call the way the turn loop finishes it: real dispatch, then the executor's commit."""
    from agent.tool_executor import _ToolCallRef, _commit_tool_result
    from model_tools import handle_function_call
    from tools.results import DEFAULT_BUDGET
    result = handle_function_call(name, args, task_id=task_id, session_id=agent.session_id)
    assert json.loads(result).get("exit_code") == 0, result
    ref = _ToolCallRef(name=name, args=args, task_id=task_id, call_id=f"call-{name}-{task_id}", trace=[])
    assert _commit_tool_result(agent, [], ref, result, budget=DEFAULT_BUDGET, tool_duration=0.1,
                               is_error=False, blocked=False, effect_disposition=None) is not None


@pytest.mark.platforms("posix")
@pytest.mark.usefixtures("child_env")
def test_a_childs_worktree_is_listed_under_its_parent_conversation(tmp_path, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from agent.subagents import spawn
    from gateway.session_worktrees import _read
    monkeypatch.setattr("agent.subagents.config._load_config", lambda: {"max_spawn_depth": 2})
    repo, lane = tmp_path / "repo", tmp_path / "repo" / ".worktrees" / "lane-1"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "base")
    _git(repo, "worktree", "add", "-q", "-b", "feat/lane-1", str(lane))

    db = open_persistence(profile_scope(home=tmp_path / "hermes"))
    kw = dict(api_key="k", base_url="https://openrouter.ai/api/v1", provider="openrouter", api_mode="chat_completions",
              model="anthropic/claude-sonnet-4.6", platform="cli", quiet_mode=True, skip_context_files=True,
              skip_memory=True, save_trajectories=False, enabled_toolsets=["terminal"])
    parent = AIAgent(session_id="parent", persistence=db, **kw)
    child = None
    try:
        parent._ensure_db_session()
        child = spawn._build_child_agent(task_index=0, goal="Fix lane one", context=None, toolsets=["terminal"],
                                         model=None, max_iterations=4, task_count=1, parent_agent=parent)
        child._ensure_db_session()
        _run_tool(parent, "parent-task", "terminal", {"command": "git status --short", "workdir": str(repo)})
        # The child's work follows its own `cd`, under a per-command workdir too (the cwd record ignores that one):
        # the session rows of both still name only their start folder.
        _run_tool(child, "child-task", "terminal", {"command": f"cd {lane} && git status --short", "workdir": str(repo)})

        authority = SimpleNamespace(sessions={"parent": SimpleNamespace(source=None)}, persistence=db)
        rows = _read(authority, SimpleNamespace(session_id="parent"))["worktrees"]
        assert {(r["path"], r["branch"], r["repo"], r["subagent_id"], r["goal"]) for r in rows} == {
            (str(repo), "main", str(repo), None, None),
            (str(repo), "main", str(repo), child._subagent_id, "Fix lane one"),
            (str(lane), "feat/lane-1", str(repo), child._subagent_id, "Fix lane one"),
        }, rows

        _git(repo, "worktree", "remove", str(lane))  # a removed worktree is finished work: its row drops
        assert {r["path"] for r in _read(authority, SimpleNamespace(session_id="parent"))["worktrees"]} == {str(repo)}
    finally:
        for agent in (child, parent):
            if agent is not None:
                agent.close()
        db.close()
