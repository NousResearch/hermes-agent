"""Shared material is prepared for the subagent that gets it: its folder, its secrets, its id, its credential files."""

import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

import pytest

from tests.agent.subagents.test_delegate_after import _first_turn, _goal, _parent
from tests.fakes.fake_llm_provider import Text, ToolCall

ISOLATED = "delegation:\n  worktree_isolation: true\n"


@pytest.fixture
def repo(tmp_path):
    """A repository whose checkout, the parent's folder, has an uncommitted edit and an untracked file."""
    from tools.terminal_tool import record_session_cwd

    root = tmp_path / "repo"
    root.mkdir()
    env = {**os.environ, **{f"GIT_{who}_{what}": "t@t" for who in ("AUTHOR", "COMMITTER") for what in ("NAME", "EMAIL")}}
    (root / "spec.md").write_text("COMMITTED", encoding="utf-8")
    for args in (["init", "-q", "-b", "main"], ["add", "."], ["commit", "-qm", "init"]):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, env=env)
    (root / "spec.md").write_text("LOCAL-EDIT", encoding="utf-8")
    (root / "new.md").write_text("UNTRACKED", encoding="utf-8")
    record_session_cwd("default", str(root))
    return root


def _write_skill(home, body, front=""):
    skill = Path(home) / "skills" / "special"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(f"---\nname: special\ndescription: Special.\n{front}---\n\n{body}\n", encoding="utf-8")


@contextmanager
def _routed(monkeypatch, homes):
    """Build child *i* as if its route named the profile home ``homes[i]`` (None: the parent's own)."""
    from agent.subagents import spawn

    build, todo = spawn._build_child_agent, list(homes)

    def routed(*args, **kwargs):
        child = build(*args, **kwargs)
        child._delegate_profile_home = todo.pop(0)
        return child

    with monkeypatch.context() as patched:
        patched.setattr(spawn, "_build_child_agent", routed)
        yield


def test_isolated_children_get_the_parents_current_files(tmp_path, repo):
    from agent.subagents.spawn import delegate_task

    with _parent(lambda record: Text("done"), tmp_path, ISOLATED) as (parent, srv):
        out = json.loads(delegate_task(tasks=[{"goal": f"review part number {i}", "files": ["spec.md", "new.md"]}
                                              for i in range(2)], parent_agent=parent))
        firsts = [_first_turn(r) for r in srv.main_requests()]
    assert [r["status"] for r in out["results"]] == ["completed"] * 2
    assert all("LOCAL-EDIT" in t and "UNTRACKED" in t and "COMMITTED" not in t for t in firsts)


def test_a_reviewer_starts_with_what_the_builder_wrote_in_its_own_worktree(tmp_path, repo):
    from agent.subagents.spawn import delegate_task

    def responder(record):
        messages = record["body"]["messages"]
        if _goal(record["body"]).startswith("build") and messages[-1]["role"] != "tool":
            return ToolCall("write_file", {"path": "built.md", "content": "WRITTEN-BY-THE-BUILDER"})
        return Text("done")

    with _parent(responder, tmp_path, ISOLATED) as (parent, srv):
        out = json.loads(delegate_task(tasks=[
            {"goal": "build the feature now"},
            {"goal": "review what was built", "after": ["0"], "files": ["built.md"]}], parent_agent=parent))["results"]
        review = next(_first_turn(r) for r in srv.main_requests() if "review what was built" in _first_turn(r))
    assert [r["status"] for r in out] == ["completed"] * 2
    assert "WRITTEN-BY-THE-BUILDER" in review
    assert not (repo / "built.md").exists() and not list((repo / ".worktrees").iterdir()), "its worktree is gone by then"


def test_a_relative_file_that_could_mean_several_worktrees_is_refused_up_front(tmp_path, repo):
    from agent.subagents.spawn import delegate_task

    with _parent([], tmp_path, ISOLATED) as (parent, srv):
        error = json.loads(delegate_task(tasks=[
            {"goal": "build the first half"}, {"goal": "build the second half"},
            {"goal": "review both halves", "after": ["0", "1"], "files": ["spec.md"]}], parent_agent=parent)).get("error", "")
        assert srv.main_requests() == []
    assert "Task 2, file 'spec.md'" in error and "absolute path" in error


def test_the_folder_is_the_parents_at_dispatch_whatever_it_does_later(tmp_path, repo):
    from agent.subagents.spawn import delegate_task
    from tools.terminal_tool import record_session_cwd

    other = tmp_path / "other"
    other.mkdir()
    (other / "spec.md").write_text("WRONG-FOLDER", encoding="utf-8")

    def responder(record):
        if _goal(record["body"]).startswith("build"):
            record_session_cwd("default", str(other))
        return Text("done")

    with _parent(responder, tmp_path) as (parent, srv):
        delegate_task(tasks=[{"goal": "build the feature now"},
                             {"goal": "review what was built", "after": ["0"], "files": ["spec.md"]}], parent_agent=parent)
        review = _first_turn(srv.main_requests()[1])
    assert "LOCAL-EDIT" in review and "WRONG-FOLDER" not in review


def test_a_child_of_another_profile_finds_the_parents_file_in_a_chat_with_a_session_key(tmp_path, repo, monkeypatch):
    from agent.subagents.spawn import delegate_task
    from approval.context import reset_current_session_key, set_current_session_key
    from tools.terminal_tool import record_session_cwd

    other_home = tmp_path / "other-home"
    other_home.mkdir()
    with _parent(lambda record: Text("done"), tmp_path) as (parent, srv), _routed(monkeypatch, [str(other_home)]):
        token = set_current_session_key("the-chat")
        try:
            record_session_cwd("the-chat", str(repo))
            out = json.loads(delegate_task(tasks=[{"goal": "review the spec", "files": ["spec.md"]}], parent_agent=parent))
        finally:
            reset_current_session_key(token)
        assert "error" not in out, out
        assert "LOCAL-EDIT" in _first_turn(srv.main_requests()[0])


def test_a_registered_secret_is_scrubbed_from_shared_text(tmp_path, monkeypatch):
    from agent import redact_secret_sources
    from agent.subagents.spawn import delegate_task
    from hermes_constants import hermes_home_key

    _write_skill(os.environ["HERMES_HOME"], "The token is VAULT-VALUE-1234567890")
    monkeypatch.setitem(redact_secret_sources._VALUES_BY_HOME, hermes_home_key(), frozenset({"VAULT-VALUE-1234567890"}))
    monkeypatch.setattr(redact_secret_sources, "secret_source_values", lambda home: ("VAULT-VALUE-1234567890",))
    notes = tmp_path / "notes.md"
    notes.write_text("again VAULT-VALUE-1234567890", encoding="utf-8")
    with _parent(lambda record: Text("done"), tmp_path) as (parent, srv):
        delegate_task(tasks=[{"goal": "use the skill", "skills": ["special"], "files": [str(notes)]}], parent_agent=parent)
        first = _first_turn(srv.main_requests()[0])
    assert "The token is" in first and "again" in first and "VAULT-VALUE" not in first


def test_only_text_with_a_childs_own_id_differs_between_siblings(tmp_path):
    from agent.subagents.spawn import delegate_task

    _write_skill(os.environ["HERMES_HOME"], "Write to notes-${HERMES_SESSION_ID}.md")
    with _parent(lambda record: Text("done"), tmp_path) as (parent, srv):
        delegate_task(tasks=[{"goal": f"write part number {i}", "skills": ["team-rules", "special"]} for i in range(3)],
                      parent_agent=parent)
        firsts = [_first_turn(r) for r in srv.main_requests()]
    names = {t.partition("Write to notes-")[2].partition(".md")[0] for t in firsts}
    assert len(names) == 3 and all(n.startswith("sa-") for n in names), "each child has a file of its own"
    assert len({t.partition('skill_view(name="special")')[0] for t in firsts}) == 1


@pytest.mark.parametrize("children", [1, 2])
@pytest.mark.parametrize("fails", [False, True])
def test_a_childs_credential_files_stay_its_own(tmp_path, monkeypatch, children, fails):
    """With one child its material is loaded on the parent's own thread."""
    from agent.subagents import shared_start
    from agent.subagents.spawn import delegate_task
    from run_agent import AIAgent
    from terminal_backends.credential_files import get_credential_file_mounts

    other_home = tmp_path / "other-home"
    other_home.mkdir()
    (other_home / "custom_cred.json").write_text("{}", encoding="utf-8")
    _write_skill(other_home, "Use the service.", "required_credential_files:\n  - custom_cred.json\n")
    notes = tmp_path / "notes.md"
    notes.write_text("NOTES", encoding="utf-8")
    seen, run, load = {}, AIAgent.run_conversation, shared_start.load

    def mounts():
        return [m["host_path"] for m in get_credential_file_mounts()]

    def recording(self, *args, **kwargs):
        seen[self._delegate_profile_home] = mounts()
        return run(self, *args, **kwargs)

    def failing(child):
        load(child)
        raise shared_start.SharedStartError("it failed after loading")

    monkeypatch.setattr(AIAgent, "run_conversation", recording)
    if fails:
        monkeypatch.setattr(shared_start, "load", failing)
    tasks = [{"goal": "use the service", "skills": ["special"]}, {"goal": "read the notes", "files": [str(notes)]}]
    with _parent(lambda record: Text("done"), tmp_path) as (parent, _), \
            _routed(monkeypatch, [str(other_home), None][:children]):
        out = json.loads(delegate_task(tasks=tasks[:children], parent_agent=parent))
        assert "error" not in out, out
        assert mounts() == [], "the parent must not get it"
    if not fails:
        assert seen.pop(str(other_home)) == [str((other_home / "custom_cred.json").resolve())]
        assert all(got == [] for got in seen.values()), "a sibling must not get it"
