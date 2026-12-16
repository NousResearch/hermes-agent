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


def _repo_with_lane(repo, lane, branch):
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "base")
    _git(repo, "worktree", "add", "-q", "-b", branch, str(lane))


def _agent_kwargs(toolsets):
    return dict(api_key="k", base_url="https://openrouter.ai/api/v1", provider="openrouter", api_mode="chat_completions",
                model="anthropic/claude-sonnet-4.6", platform="cli", quiet_mode=True, skip_context_files=True,
                skip_memory=True, save_trajectories=False, enabled_toolsets=toolsets)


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
    _repo_with_lane(repo, lane, "feat/lane-1")

    db = open_persistence(profile_scope(home=tmp_path / "hermes"))
    parent = AIAgent(session_id="parent", persistence=db, **_agent_kwargs(["terminal"]))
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

        authority = SimpleNamespace(persistence=db)
        rows = _read(authority, "parent")["worktrees"]
        assert {(r["path"], r["branch"], r["repo"], r["subagent_id"], r["goal"]) for r in rows} == {
            (str(repo), "main", str(repo), None, None),
            (str(repo), "main", str(repo), child._subagent_id, "Fix lane one"),
            (str(lane), "feat/lane-1", str(repo), child._subagent_id, "Fix lane one"),
        }, rows

        _git(repo, "worktree", "remove", str(lane))  # a removed worktree is finished work: its row drops
        assert {r["path"] for r in _read(authority, "parent")["worktrees"]} == {str(repo)}
    finally:
        for agent in (child, parent):
            if agent is not None:
                agent.close()
        db.close()


def test_checkouts_a_call_names_behind_git_options_a_cd_or_a_multi_file_patch(tmp_path):
    from agent.session_worktrees import _DIRS_BY_TOOL
    repo = tmp_path / "repo"
    lane_a, lane_b = repo / ".worktrees" / "a", repo / ".worktrees" / "b"
    lane_a.mkdir(parents=True)
    lane_b.mkdir()
    terminal = _DIRS_BY_TOOL["terminal"]
    # A value-taking option before -C does not end the option scan.
    assert str(lane_a) in terminal({"command": f"git -c core.quotePath=false -C {lane_a} status"}, str(repo), None)
    # A relative -C after a cd resolves where the command moved to.
    moved = terminal({"command": "cd .worktrees/a && git -C ../b status", "workdir": str(repo)}, str(repo),
                     json.dumps({"exit_code": 0, "cwd": str(lane_a)}))
    assert str(lane_b) in moved and str(repo / "b") not in moved
    # A V4A patch edits every file its headers name; the result reports where each landed.
    body = f"*** Begin Patch\n*** Update File: {lane_a}/x.py\n*** Update File: {lane_b}/y.py\n*** End Patch"
    result = json.dumps({"success": True, "files_modified": [f"{lane_a}/x.py", f"{lane_b}/y.py"]})
    assert _DIRS_BY_TOOL["patch"]({"mode": "patch", "patch": body}, str(repo), result) == [str(lane_a), str(lane_b)]


def test_a_lane_that_returns_to_a_checkout_lists_it_last():
    from agent.session_worktrees import _merge
    a, b = {"path": "/a", "subagent_id": "sa-1", "goal": "g"}, {"path": "/b", "subagent_id": "sa-1", "goal": "g"}
    chat = {"path": "/a", "subagent_id": None, "goal": None}
    entries = _merge(_merge([chat], [a]), [b])
    assert _merge(entries, [a])[-1] == a  # back in /a: the lane's latest row names /a again
    assert _merge(entries, [b]) == entries  # already where it is: no write
    assert _merge(entries, [chat]) == entries  # the chat's own rows never reorder


@pytest.mark.platforms("posix")
@pytest.mark.usefixtures("child_env")
def test_a_lane_is_labelled_with_the_checkout_its_command_ended_in(tmp_path, monkeypatch):
    """One call that starts in one checkout and ends in another lists the one it ended in last, whatever
    the paths' alphabetical order: Desktop labels a subagent with its last row."""
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from agent.subagents import spawn
    from gateway.session_worktrees import _read
    monkeypatch.setattr("agent.subagents.config._load_config", lambda: {"max_spawn_depth": 2})
    repo, lane = tmp_path / "z-main", tmp_path / "a-lane"  # the lane sorts BEFORE the checkout it left
    _repo_with_lane(repo, lane, "feat/a")
    db = open_persistence(profile_scope(home=tmp_path / "hermes"))
    parent = AIAgent(session_id="parent", persistence=db, **_agent_kwargs(["terminal"]))
    child = None
    try:
        parent._ensure_db_session()
        child = spawn._build_child_agent(task_index=0, goal="Lane a", context=None, toolsets=["terminal"],
                                         model=None, max_iterations=4, task_count=1, parent_agent=parent)
        child._ensure_db_session()
        _run_tool(child, "child-task", "terminal", {"command": "cd ../a-lane && git status --short", "workdir": str(repo)})
        mine = [r for r in _read(SimpleNamespace(persistence=db), "parent")["worktrees"]
                if r["subagent_id"] == child._subagent_id]
        assert [(r["path"], r["branch"]) for r in mine] == [(str(repo), "main"), (str(lane), "feat/a")], mine
    finally:
        for agent in (child, parent):
            if agent is not None:
                agent.close()
        db.close()


@pytest.mark.platforms("posix")
@pytest.mark.usefixtures("child_env")
def test_a_file_written_from_execute_code_records_its_checkout(tmp_path):
    """A tool called through the execute_code bridge records like the same call made directly: the turn
    loop's real sequential executor runs a real execute_code cell whose script calls write_file."""
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from gateway.session_worktrees import _read
    repo, lane = tmp_path / "repo", tmp_path / "repo" / ".worktrees" / "lane-1"
    _repo_with_lane(repo, lane, "feat/lane-1")
    db = open_persistence(profile_scope(home=tmp_path / "hermes"))
    agent = AIAgent(session_id="parent", persistence=db, **_agent_kwargs(["code_execution", "file"]))
    try:
        agent._ensure_db_session()
        code = f"from hermes_tools import write_file\nprint(write_file({str(lane / 'x.txt')!r}, 'hello'))"
        call = SimpleNamespace(id="call-exec", type="function",
                               function=SimpleNamespace(name="execute_code", arguments=json.dumps({"code": code})))
        messages: list = []
        agent._execute_tool_calls_sequential(SimpleNamespace(content="", tool_calls=[call]), messages, "exec-task")
        assert (lane / "x.txt").read_text() == "hello", messages
        rows = _read(SimpleNamespace(persistence=db), "parent")["worktrees"]
        assert [(r["path"], r["branch"], r["subagent_id"]) for r in rows] == [(str(lane), "feat/lane-1", None)], rows
    finally:
        agent.close()
        db.close()
