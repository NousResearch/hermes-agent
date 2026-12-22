"""On a Windows host, a file tool whose files live on another backend refuses a network-share path
without looking it up here: the lookup alone contacts the named server."""

import json
import os
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from acp_adapter import edit_approval
from agent import session_worktrees, tool_dispatch_helpers, tool_executor
from agent.file_safety import names_network_share, names_other_share
from agent.subagents import resumable
from agent.subdirectory_hints import SubdirectoryHintTracker
from agent.turn_explainers import TurnExplainersMixin
from terminal_backends import workspace_paths
from terminal_backends.workspace_paths import lookup_contacts_share, network_share_error
from tests.tools.test_delegate_resumable_pins import _parent, _run
from tools import results, terminal_tool
from tools.builtin.files import tool as file_tools
from tools.builtin.files.models import PatchResult, ReadResult, SearchMatch, SearchResult, WriteResult
from tools.terminal_tool_result import finalize_foreground_result

SHARES = ["//files.example/team/x", "\\\\files.example\\team\\x", "/\\files.example/team/x", " //files.example/team/x"]
OTHERS = ["/workspace/x", "x", "~/x", "a//b", "C:\\work\\x", "\\\\?\\C:\\work\\x", "\\work\\x"]


@pytest.mark.parametrize("path", SHARES)
def test_share_spellings(path):
    assert names_network_share(path)


@pytest.mark.parametrize("path", OTHERS)
def test_ordinary_paths_are_not_shares(path):
    assert not names_network_share(path)


@pytest.mark.parametrize("backend", ["docker", "ssh"])
def test_share_is_refused_only_for_another_backend_on_windows(monkeypatch, backend):
    monkeypatch.setenv("TERMINAL_ENV", backend)
    monkeypatch.setattr("terminal_backends.workspace_paths._live_or_started_env", lambda _task: None)
    monkeypatch.setattr("hermes_constants.get_subprocess_home", lambda: "/home/u")
    for path in (*SHARES, "~///files.example/team/x"):  # joining the last one onto a home drops the home
        assert "network share" in (network_share_error(path, windows=True) or ""), path
        assert network_share_error(path, windows=False) is None
    for path in ("/workspace/x", "x", "~/x"):
        assert network_share_error(path, windows=True) is None, path
    monkeypatch.setenv("TERMINAL_ENV", "local")
    assert network_share_error(SHARES[0], windows=True) is None
    assert network_share_error(SHARES[0], args={"device": "agent"}, windows=True) is None
    assert "network share" in (network_share_error(SHARES[0], args={"device": "user"}, windows=True) or "")


def test_relative_path_under_a_share_like_sandbox_directory_is_refused(monkeypatch):
    """A shell keeps the double slash of ``cd //srv/data``, so a relative path can name a share too."""
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setattr(terminal_tool, "tool_session_cwd", lambda _task: "//srv/data")
    assert "network share" in (network_share_error("x", windows=True) or "")


@pytest.fixture
def looked_up(monkeypatch):
    """Every host lookup of a ``files.example`` path, refused before it leaves the test."""
    seen = []

    def watch(name):
        real = getattr(os, name)

        def wrapped(path, *args, **kwargs):
            if "files.example" in str(path):
                seen.append((name, path))
                raise OSError("not looked up in a test")
            return real(path, *args, **kwargs)

        monkeypatch.setattr(os, name, wrapped)

    for name in ("stat", "lstat", "readlink", "open"):
        watch(name)
    real_realpath = os.path.realpath

    def realpath(path, **kwargs):
        if "files.example" in str(path):
            seen.append(("realpath", path))
            return str(path)
        return real_realpath(path, **kwargs)

    monkeypatch.setattr(os.path, "realpath", realpath)
    real_isdir = os.path.isdir  # its own system call on Windows, past the ``os.stat`` watched above

    def isdir(path):
        if "files.example" in str(path):
            seen.append(("isdir", path))
            return False
        return real_isdir(path)

    monkeypatch.setattr(os.path, "isdir", isdir)
    return seen


@pytest.fixture
def windows_rules(monkeypatch):
    """The Windows answers of the two text checks, on any host."""
    for check in (network_share_error, lookup_contacts_share, names_other_share, edit_approval._is_remote_edit_on_share):
        monkeypatch.setitem(check.__kwdefaults__, "windows", True)
    monkeypatch.setattr("terminal_backends.workspace_paths._live_or_started_env", lambda _task: None)


# Where a call's files live: another terminal backend, or (on the local one) the machine ``device`` names.
ELSEWHERE = [("docker", {}), ("ssh", {}), ("local", {"device": "user"})]


@pytest.mark.parametrize("backend,where", ELSEWHERE)
def test_hint_discovery_skips_a_share(monkeypatch, tmp_path, looked_up, windows_rules, backend, where):
    monkeypatch.setenv("TERMINAL_ENV", backend)
    tracker = SubdirectoryHintTracker(working_dir=str(tmp_path))
    for tool, args in (("read_file", {"path": SHARES[0]}), ("terminal", {"command": f"cat {SHARES[0]}", "workdir": SHARES[0]})):
        assert tracker.check_tool_call(tool, {**args, **where}) is None
    assert looked_up == []


def test_hint_discovery_keeps_a_project_on_a_share():
    project = Path("//files.example/team")
    assert not names_other_share("//files.example/team/sub/x", project, windows=True)
    assert names_other_share("//elsewhere.example/team/x", project, windows=True)
    assert not names_other_share("//elsewhere.example/team/x", project, windows=False)


@pytest.mark.parametrize("backend,where", ELSEWHERE)
@pytest.mark.parametrize("tool,args", [
    ("write_file", {"path": SHARES[0], "content": "x"}),
    ("patch", {"path": SHARES[0], "old_string": "a", "new_string": "b"}),
    ("patch", {"patch": f"*** Begin Patch\n*** Delete File: {SHARES[0]}\n*** End Patch"}),
])
def test_failed_edit_of_a_share_is_reported_without_a_lookup(monkeypatch, looked_up, windows_rules, backend, where, tool, args):
    monkeypatch.setenv("TERMINAL_ENV", backend)
    if where:  # a device call's own path resolution is text on Windows; this host's follows links
        monkeypatch.setattr("agent.turn_explainers._file_mutation_identity", lambda path, _task: path)
    agent = SimpleNamespace(_turn_failed_file_mutations={})
    TurnExplainersMixin._record_file_mutation_result(agent, tool, {**args, **where}, json.dumps({"error": "refused"}), True)
    failed = TurnExplainersMixin._file_mutations_still_failed(agent._turn_failed_file_mutations)
    assert "refused" in TurnExplainersMixin._format_file_mutation_failure_footer(failed)
    assert looked_up == []


def test_failed_edit_of_a_share_on_the_local_backend_is_still_checked(monkeypatch, looked_up, windows_rules):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    agent = SimpleNamespace(_turn_failed_file_mutations={})
    TurnExplainersMixin._record_file_mutation_result(
        agent, "write_file", {"path": SHARES[0]}, json.dumps({"error": "disk full"}), True)
    assert "stat" in agent._turn_failed_file_mutations[SHARES[0]]
    assert "stat" in [name for name, _path in looked_up]


@pytest.mark.parametrize("backend,where", [("ssh", {}), ("local", {"device": "build-box"})])
@pytest.mark.parametrize("tool,args", [
    ("write_file", {"path": SHARES[0]}), ("terminal", {"command": "rm -rf build", "workdir": SHARES[0]})])
def test_no_checkpoint_of_a_share(monkeypatch, windows_rules, backend, where, tool, args):
    monkeypatch.setenv("TERMINAL_ENV", backend)
    agent = SimpleNamespace(_checkpoint_mgr=MagicMock(enabled=True), quiet_mode=True, tool_progress_callback=None,
                            tool_start_callback=None, _touch_activity=lambda *_: None)
    ref = tool_executor._ToolCallRef(tool, {**args, **where}, "default", "call-1", [])
    tool_executor._begin_tool_execution(agent, ref, None)
    assert agent._checkpoint_mgr.method_calls == []
    ref = tool_executor._ToolCallRef("terminal", {"command": "rm -rf build", "workdir": "/srv/app"}, "default", "call-2", [])
    tool_executor._begin_tool_execution(agent, ref, None)
    agent._checkpoint_mgr.ensure_checkpoint.assert_called_once_with("/srv/app", "before terminal: rm -rf build")


@pytest.mark.parametrize("backend,where", ELSEWHERE)
def test_edit_approval_refuses_a_share_before_its_path_checks(monkeypatch, looked_up, windows_rules, backend, where):
    monkeypatch.setenv("TERMINAL_ENV", backend)
    asked = []
    token = edit_approval.set_edit_approval_requester(
        lambda proposal: asked.append(proposal) or edit_approval.should_auto_approve_edit(proposal, "session"))
    try:
        blocked = edit_approval.maybe_require_edit_approval("write_file", {"path": SHARES[0], "content": "x", **where})
    finally:
        edit_approval.reset_edit_approval_requester(token)
    assert "network share" in json.loads(blocked)["error"]
    assert asked == [] and looked_up == []


def test_device_call_is_not_searched_for_a_checkout_here(monkeypatch, looked_up):
    monkeypatch.setattr("terminal_backends.lifecycle.get_active_env", lambda _task: SimpleNamespace(env_type="local"))
    for args in ({"command": f"git -C {SHARES[0]} status", "workdir": SHARES[0]}, {"command": "ls", "workdir": SHARES[0]}):
        session_worktrees.note_tool_call(SimpleNamespace(), "terminal", {**args, "device": "user"}, "t", "{}")
        assert looked_up == []
    session_worktrees.note_tool_call(SimpleNamespace(), "terminal", args, "t", "{}")
    assert looked_up  # the same call on this host is


def test_pruning_does_not_look_for_an_archive_on_a_share(monkeypatch, looked_up, windows_rules):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    assert results._readback_archive_path("read_file", json.dumps({"path": SHARES[0], "device": "user"})) is None
    assert looked_up == []


@pytest.mark.parametrize("backend", ["docker", "ssh", "modal"])
@pytest.mark.parametrize("before", ["/root", "//files.example/team/"])  # the ``cd`` itself, then any later command
def test_terminal_result_compares_sandbox_folders_as_text(looked_up, backend, before):
    out = json.loads(finalize_foreground_result(
        command="true", result={"output": "", "returncode": 0, "cwd": "//files.example/team", "cwd_observed": True},
        env=SimpleNamespace(), env_type=backend, effective_task_id="t", task_id="t", session_id=None, session_key="t",
        workdir=None, command_cwd=before, approval_note=None))
    assert out.get("cwd") == ("//files.example/team" if before == "/root" else None)
    assert looked_up == []


@pytest.mark.parametrize("backend,windows", [("docker", True), ("ssh", True), ("local", True), ("docker", False)])
def test_delegated_child_in_a_share_like_sandbox_folder(monkeypatch, tmp_path, looked_up, backend, windows):
    """Start, move and stop of its saved state, which keeps the last folder that is not a share."""
    monkeypatch.setenv("TERMINAL_ENV", backend)
    monkeypatch.setitem(resumable._child_cwd.__kwdefaults__, "windows", windows)
    parent = _parent()
    run = _run(parent, "kid")
    terminal_tool.record_session_cwd(run.child_task_id, str(tmp_path))
    resumable.record_start(run)
    terminal_tool.record_session_cwd(run.child_task_id, "//files.example/team")
    resumable.checkpoint(run)
    resumable.record_stop(run, {"status": "interrupted"})
    saved = resumable._write(resumable._db_path_for(parent), lambda ledger: resumable._row(ledger, "kid"))
    if backend == "local" or not windows:  # as before
        assert looked_up and saved["cwd"] == "//files.example/team"
    else:
        assert looked_up == [] and saved["cwd"] == os.path.realpath(tmp_path)


HOME = "//files.example/users/me"  # this host's own home, kept on a share


@pytest.fixture(params=["ssh", "device"])
def remote_home(request, monkeypatch, looked_up, windows_rules):
    """A task on another machine whose home is ``/home/u``, while this host's home is on a share."""
    monkeypatch.setattr("hermes_constants.get_subprocess_home", lambda: HOME)
    if request.param == "ssh":
        monkeypatch.setenv("TERMINAL_ENV", "ssh")
        env = SimpleNamespace(_remote_home="/home/u", _remote_home_detected=True)
        monkeypatch.setattr(workspace_paths, "_live_or_started_env", lambda _task: env)
        return env
    monkeypatch.setattr(workspace_paths, "_bound_env_type", lambda _task: "device")
    monkeypatch.setattr(workspace_paths, "_device_route",
                        lambda _task: SimpleNamespace(descriptor={"os": "linux", "home": "/home/u"}))
    return None


def test_remote_home_path_is_judged_by_the_remote_home(remote_home):
    for path in ("~", "~/notes.txt", "~/a/../notes.txt"):
        assert network_share_error(path) is None, path
    for path in (*SHARES[:3], "~///files.example/team/x", "~/\\\\files.example\\team\\x"):
        assert "network share" in (network_share_error(path) or ""), path


def test_unknown_or_share_like_remote_home_is_still_refused(monkeypatch, windows_rules):
    """Until the ssh home is known, later checks would expand ``~`` here."""
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setattr("hermes_constants.get_subprocess_home", lambda: HOME)
    assert "network share" in (network_share_error("~/notes.txt") or "")
    env = SimpleNamespace(_remote_home="//srv/u", _remote_home_detected=True)
    monkeypatch.setattr(workspace_paths, "_live_or_started_env", lambda _task: env)
    assert "network share" in (network_share_error("~/notes.txt") or "")


def test_file_tools_open_a_remote_home_path_without_looking_it_up_here(monkeypatch, remote_home, looked_up):
    monkeypatch.setattr("tools.skill_lock._guard_state", lambda: ([("kept", "/skills/kept")], None))
    ops = MagicMock(env=SimpleNamespace(uses_host_filesystem=False))
    ops.read_file.return_value = ReadResult(content="1|a", total_lines=1, file_size=1)
    ops.write_file.return_value = WriteResult(bytes_written=4)
    ops.patch_replace.return_value = PatchResult(success=True, files_modified=["/home/u/notes.txt"])
    ops.search.return_value = SearchResult(matches=[SearchMatch(path="~/notes.txt", line_number=1, content="hit")], total_count=1)
    monkeypatch.setattr(file_tools, "_get_file_ops", lambda _task="default": ops)
    for outcome in (
        file_tools.read_file_tool("~/notes.txt"),
        file_tools.write_file_tool("~/notes.txt", "data"),
        file_tools.patch_tool(path="~/notes.txt", old_string="a", new_string="b"),
        file_tools.search_tool("hit", path="~/notes.txt"),
    ):
        assert "network share" not in outcome and "omitted" not in outcome, outcome
        assert not json.loads(outcome).get("error"), outcome
    assert ops.read_file.called and ops.write_file.called and ops.patch_replace.called and ops.search.called
    # The write guards look up this host's own home whatever the call's path is; the path itself never is.
    assert [seen for seen in looked_up if "notes.txt" in str(seen[1])] == []


def test_no_checkpoint_of_this_hosts_home_for_a_remote_home_path(remote_home):
    agent = SimpleNamespace(_checkpoint_mgr=MagicMock(enabled=True), quiet_mode=True, tool_progress_callback=None,
                            tool_start_callback=None, _touch_activity=lambda *_: None)
    for tool, args in (("terminal", {"command": "rm -rf build", "workdir": "~/app"}), ("write_file", {"path": "~/notes.txt"})):
        tool_executor._begin_tool_execution(agent, tool_executor._ToolCallRef(tool, args, "default", "call-1", []), None)
    assert agent._checkpoint_mgr.method_calls == []


@pytest.mark.parametrize("device", ["user", "build-box"])
@pytest.mark.parametrize("path", ["a.txt", "~/a.txt"])
def test_device_edit_from_a_project_on_a_share_asks(monkeypatch, looked_up, windows_rules, device, path):
    """The device's folder is not known before dispatch, so only the path's own text can refuse the edit here."""
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setattr("hermes_constants.get_subprocess_home", lambda: HOME)
    # As ``_anchor`` joins them on Windows, where nothing is looked up.
    monkeypatch.setattr(workspace_paths, "_resolve_path_for_task",
                        lambda name, _task="default": PurePosixPath(HOME if name[0] == "~" else "//files.example/proj", name.removeprefix("~/")))
    asked = []

    def requester(proposal):
        asked.append(proposal.path)
        assert not edit_approval.should_auto_approve_edit(proposal, "session", "//files.example/proj")
        assert not edit_approval.should_auto_approve_edit(proposal, "workspace_session", "//files.example/proj")
        return True

    token = edit_approval.set_edit_approval_requester(requester)
    try:
        for args in ({"path": path, "content": "x"}, {"path": SHARES[0], "content": "x"}):
            blocked = edit_approval.maybe_require_edit_approval("write_file", {**args, "device": device})
            assert blocked is None if args["path"] == path else "network share" in blocked
        assert edit_approval.maybe_require_edit_approval(
            "patch", {"patch": f"*** Begin Patch\n*** Delete File: {path}\n*** End Patch", "device": device}) is None
    finally:
        edit_approval.reset_edit_approval_requester(token)
    assert len(asked) == 2 and looked_up == []


def test_failed_device_edit_from_a_project_on_a_share_is_reported_without_a_lookup(monkeypatch, looked_up, windows_rules):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setattr(workspace_paths, "_resolve_path_for_task", lambda name, _task="default": PurePosixPath("//files.example/proj", name))
    agent = SimpleNamespace(_turn_failed_file_mutations={})
    TurnExplainersMixin._record_file_mutation_result(
        agent, "write_file", {"path": "a.txt", "device": "user"}, json.dumps({"error": "refused"}), True)
    assert "a.txt" in agent._turn_failed_file_mutations and looked_up == []


def test_edit_on_an_ssh_machine_with_an_unknown_home_asks(monkeypatch, looked_up, windows_rules):
    monkeypatch.setenv("HOME", HOME)
    monkeypatch.setenv("USERPROFILE", HOME)
    proposal = edit_approval.EditProposal("write_file", "~/a.txt", None, "x", {})
    assert not edit_approval.should_auto_approve_edit(proposal, "session")
    assert looked_up == []


def test_edit_approval_of_a_remote_home_path(remote_home, looked_up):
    asked = []
    token = edit_approval.set_edit_approval_requester(
        lambda proposal: asked.append(proposal.path) or edit_approval.should_auto_approve_edit(proposal, "session"))
    try:
        assert edit_approval.maybe_require_edit_approval("write_file", {"path": "~/notes.txt", "content": "x"}) is None
    finally:
        edit_approval.reset_edit_approval_requester(token)
    assert asked == ["/home/u/notes.txt"] and looked_up == []


def test_local_edit_of_a_project_on_a_share_keeps_auto_approve(looked_up, windows_rules):
    proposal = edit_approval.EditProposal("write_file", "//files.example/proj/a.txt", None, "x", {})
    assert edit_approval.should_auto_approve_edit(proposal, "workspace_session", "//files.example/proj")


def test_device_edit_from_an_ordinary_project_keeps_auto_approve(monkeypatch, tmp_path, windows_rules):
    for args in ({"device": "user"}, {}):
        proposal = edit_approval.EditProposal("write_file", str(tmp_path / "a.txt"), None, "x", args)
        assert edit_approval.should_auto_approve_edit(proposal, "workspace_session", str(tmp_path))


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("backend", ["docker", "ssh"])
def test_file_tools_never_look_a_share_up_on_the_host(monkeypatch, looked_up, backend):
    """Planning the batch, the checkpoint before an edit, all four tools and their search hits."""
    monkeypatch.setenv("TERMINAL_ENV", backend)
    ops = SimpleNamespace(env=SimpleNamespace(uses_host_filesystem=False), search=lambda **_kw: SearchResult(
        matches=[SearchMatch(path=SHARES[0], line_number=1, content="hit")], total_count=1))
    monkeypatch.setattr(file_tools, "_get_file_ops", lambda _task="default": ops)

    for share in SHARES[:3]:  # the last one is only a share once a backend strips it
        tool_dispatch_helpers._extract_parallel_scope_paths("read_file", {"path": share})
        agent = SimpleNamespace(_checkpoint_mgr=MagicMock(enabled=True))
        tool_executor._ensure_file_checkpoint(agent, "write_file", {"path": share}, "default")
        agent._checkpoint_mgr.ensure_checkpoint.assert_not_called()
        for outcome in (
            file_tools.read_file_tool(share),
            file_tools.write_file_tool(share, "data"),
            file_tools.patch_tool(path=share, old_string="a", new_string="b"),
            file_tools.patch_tool(patch=f"*** Begin Patch\n*** Delete File: {share}\n*** End Patch"),
            file_tools.search_tool("x", path=share),
        ):
            assert "network share" in json.loads(outcome)["error"], share
    found = json.loads(file_tools.search_tool("hit", path="/workspace"))
    assert "_omitted" in found, found
    assert looked_up == []
