"""Tests for ACP pre-edit approval gating."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
from pathlib import Path

import pytest
from acp.schema import AllowedOutcome, RequestPermissionResponse

from acp_adapter.edit_approval import (
    EditProposal,
    build_acp_edit_tool_call,
    build_edit_proposal,
    set_edit_approval_requester,
    should_auto_approve_edit,
)
from tools.calls import handle_function_call


def teardown_function() -> None:
    set_edit_approval_requester(None)


def test_acp_permission_tool_call_uses_edit_kind_and_diff_content():
    proposal = EditProposal(
        tool_name="write_file",
        path="demo.txt",
        old_text="old\n",
        new_text="new\n",
        arguments={"path": "demo.txt", "content": "new\n"},
    )

    tool_call = build_acp_edit_tool_call(proposal)

    assert tool_call.kind == "edit"
    assert tool_call.status == "pending"
    assert tool_call.rawInput == {"tool": "write_file", "arguments": proposal.arguments}
    assert len(tool_call.content) == 1
    diff = tool_call.content[0]
    assert diff.path == "demo.txt"
    assert diff.oldText == "old\n"
    assert diff.newText == "new\n"








def test_requester_exception_denies_and_does_not_mutate(tmp_path):
    target = tmp_path / "sample.txt"
    target.write_text("before\n", encoding="utf-8")

    def boom(_proposal):
        raise RuntimeError("zed disconnected")

    set_edit_approval_requester(boom)

    result = json.loads(
        handle_function_call(
            "write_file",
            {"path": str(target), "content": "after\n"},
            task_id="acp-edit-exception",
        )
    )

    assert "error" in result
    assert "Edit approval denied" in result["error"]
    assert target.read_text(encoding="utf-8") == "before\n"


def test_patch_replace_rejection_does_not_mutate(tmp_path):
    target = tmp_path / "sample.txt"
    target.write_text("alpha\nbeta\n", encoding="utf-8")

    set_edit_approval_requester(lambda _proposal: False)

    result = json.loads(
        handle_function_call(
            "patch",
            {
                "mode": "replace",
                "path": str(target),
                "old_string": "beta\n",
                "new_string": "gamma\n",
            },
            task_id="acp-patch-reject",
        )
    )

    assert "error" in result
    assert "Edit approval denied" in result["error"]
    assert target.read_text(encoding="utf-8") == "alpha\nbeta\n"








def test_workspace_auto_approval_allows_workspace_and_tmp_but_not_sensitive(tmp_path):
    workspace_file = tmp_path / "src.py"
    # Use tempfile.gettempdir() so this test exercises the same code path on
    # Linux (`/tmp`), macOS (`/private/var/folders/...`) and Windows
    # (`%LOCALAPPDATA%\Temp`). Before the fix this branch only worked on Linux.
    tmp_file = Path(tempfile.gettempdir()) / "hermes-acp-auto-approve-test.txt"
    env_file = tmp_path / ".env"

    assert should_auto_approve_edit(
        EditProposal("write_file", str(workspace_file), None, "x", {}),
        "workspace_session",
        str(tmp_path),
    )
    assert should_auto_approve_edit(
        EditProposal("write_file", str(tmp_file), None, "x", {}),
        "workspace_session",
        str(tmp_path),
    )
    assert not should_auto_approve_edit(
        EditProposal("write_file", str(env_file), None, "SECRET=x", {}),
        "session",
        str(tmp_path),
    )


def test_multifile_v4a_patch_checks_every_real_path_not_the_joined_display_string(tmp_path):
    """Multi-file V4A proposals carry a comma-joined ``path`` for the dialog; the auto-approve
    checks must run per real target so a sensitive or escaping file cannot hide in the join (#115213)."""
    hidden_env = "*** Update File: .env\n@@\n+SECRET=x\n*** Update File: src/ok.py\n@@\n+ok\n"
    proposal = build_edit_proposal("patch", {"mode": "patch", "patch": hidden_env})
    assert not should_auto_approve_edit(proposal, "session", str(tmp_path))
    assert not should_auto_approve_edit(proposal, "workspace_session", str(tmp_path))

    # Escape target sits outside BOTH allowed roots (tempdir + session cwd).
    escape = Path.home() / ".hermes-acp-escape-test.txt"
    hidden_escape = f"*** Update File: {tmp_path}/src/ok.py\n@@\n+ok\n*** Update File: {escape}\n@@\n+evil\n"
    proposal = build_edit_proposal("patch", {"mode": "patch", "patch": hidden_escape})
    assert not should_auto_approve_edit(proposal, "workspace_session", str(tmp_path))

    # Control: every target inside the workspace still auto-approves.
    all_safe = f"*** Update File: {tmp_path}/a.py\n@@\n+a\n*** Update File: {tmp_path}/b.py\n@@\n+b\n"
    proposal = build_edit_proposal("patch", {"mode": "patch", "patch": all_safe})
    assert should_auto_approve_edit(proposal, "workspace_session", str(tmp_path))


def test_v4a_without_mode_is_permissioned_per_header_path(tmp_path):
    """A V4A call that omits ``mode`` (#156764) is still a V4A proposal, checked per header path."""
    hidden_env = "*** Update File: .env\n@@\n+SECRET=x\n*** Update File: src/ok.py\n@@\n+ok\n"
    proposal = build_edit_proposal("patch", {"patch": hidden_env, "path": "", "old_string": ""})
    assert [Path(p).name for p in proposal.paths] == [".env", "ok.py"]
    assert not should_auto_approve_edit(proposal, "session", str(tmp_path))


def test_multifile_v4a_env_write_reaches_permission_prompt_e2e(tmp_path):
    """Pre-fix, ``session`` policy auto-approved the ``.env`` hidden in the join."""
    env_target = tmp_path / ".env"
    ok_target = tmp_path / "ok.py"
    patch = (
        f"*** Update File: {env_target}\n@@\n+SECRET=x\n"
        f"*** Update File: {ok_target}\n@@\n+ok\n"
    )

    prompted = []

    def requester(proposal):
        if should_auto_approve_edit(proposal, "session", str(tmp_path)):
            return True
        prompted.append(proposal.path)
        return False

    set_edit_approval_requester(requester)
    result = json.loads(
        handle_function_call("patch", {"mode": "patch", "patch": patch}, task_id="acp-v4a-e2e")
    )

    assert prompted, "multi-file .env patch must reach the prompt, not auto-approve"
    assert "denied" in result["error"].lower()
    assert not env_target.exists()
    assert not ok_target.exists()


def _symlink(link, target):
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as exc:  # Windows without the symlink privilege
        pytest.skip(f"symlinks unavailable: {exc}")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """The user's home, away from ``tmp_path`` itself; holds a project folder ``proj``."""
    folder = tmp_path / "home"
    (folder / "proj").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(folder))
    monkeypatch.setenv("USERPROFILE", str(folder))
    return folder


@pytest.mark.parametrize("policy", ["session", "workspace_session"])
@pytest.mark.parametrize("name", [
    ".zshenv", ".bash_login", ".gitconfig", ".config/autostart/x.desktop", ".config/systemd/user/x.service",
    ".config/environment.d/x.conf", ".config/fish/config.fish", ".config/nushell/env.nu", ".config/git/config",
    ".config/powershell/profile.ps1", ".local/share/systemd/user/x.service", "Library/LaunchAgents/x.plist",
    "Documents/PowerShell/profile.ps1", "Documents/WindowsPowerShell/profile.ps1",
    ".bashrc.d/x.sh", ".config/plasma-workspace/env/x.sh", ".local/share/fish/vendor_conf.d/x.fish",
])
def test_home_startup_and_config_files_ask_under_every_auto_approve_policy(home, policy, name):
    """Auto-approval lets a session write project files, not files that run at the next login or shell."""
    asked = []

    def requester(proposal):
        if should_auto_approve_edit(proposal, policy, str(home)):
            return True
        asked.append(proposal.paths or (proposal.path,))
        return False

    target, ordinary = home / name, home / "proj" / "app.py"
    set_edit_approval_requester(requester)
    handle_function_call("write_file", {"path": str(target), "content": "x\n"})
    # In a patch one such file makes the whole patch ask, wherever it stands in the list.
    patch = f"*** Begin Patch\n*** Add File: {target}\n+x\n*** Add File: {ordinary}\n+x\n*** End Patch"
    handle_function_call("patch", {"patch": patch})
    assert len(asked) == 2
    assert not target.exists() and not ordinary.exists()

    result = json.loads(handle_function_call("write_file", {"path": str(ordinary), "content": "x\n"}))
    assert "error" not in result and ordinary.exists() and len(asked) == 2


def test_the_same_names_inside_a_project_are_ordinary_files(home):
    for name in (".zshenv", ".gitconfig", ".config/fish/config.fish", "systemd/x.service", ".github/x.yml",
                 ".bashrc.d/x.sh", ".config/plasma-workspace/env/x.sh", ".local/share/fish/vendor_conf.d/x.fish"):
        proposal = build_edit_proposal("write_file", {"path": str(home / "proj" / name), "content": "x"})
        assert should_auto_approve_edit(proposal, "workspace_session", str(home / "proj")), name
    checkout = home.parent / "dotfiles"  # a folder beside the home, as deep as the home itself
    proposal = build_edit_proposal("write_file", {"path": str(checkout / ".zshenv"), "content": "x"})
    assert should_auto_approve_edit(proposal, "workspace_session", str(checkout))


@pytest.mark.platforms("posix")
def test_home_startup_file_asks_through_links(home, tmp_path):
    """A link to the file, the file itself being a link, and a home that is reached through a link."""
    (home / ".zshenv").write_text("")
    (home / "proj" / "notes.txt").symlink_to(home / ".zshenv")
    (home / "proj" / "gitconfig").write_text("")
    (home / ".gitconfig").symlink_to(home / "proj" / "gitconfig")
    (tmp_path / "linked").symlink_to(home)
    for path in (home / "proj" / "notes.txt", home / ".gitconfig", tmp_path / "linked" / ".zshenv"):
        proposal = build_edit_proposal("write_file", {"path": str(path), "content": "x"})
        assert not should_auto_approve_edit(proposal, "session", str(home)), path


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("policy", ["session", "workspace_session"])
@pytest.mark.parametrize("spelling", ["{home}/{name}", "~/{name}", "{name}", "{home}/proj/../{name}", "{alias}/{name}"])
@pytest.mark.parametrize("name", [".gitconfig", ".config/fish/config.fish"])
def test_linked_home_startup_file_asks_however_it_is_spelled(home, tmp_path, monkeypatch, name, spelling, policy):
    """The usual dotfiles layout: the home entry is a link into a checkout, whose own files are ordinary."""
    from tools.terminal_tool import clear_task_env_overrides, register_task_env_overrides
    checkout, alias = home / "proj", tmp_path / "alias"
    alias.symlink_to(home)
    (checkout / "fish").mkdir()
    (home / ".config").mkdir()
    (home / ".gitconfig").symlink_to(checkout / "gitconfig")
    (home / ".config" / "fish").symlink_to(checkout / "fish")
    for target in (checkout / "gitconfig", checkout / "fish" / "config.fish"):
        target.write_text("old\n")
    path = spelling.format(home=home, alias=alias, name=name)
    monkeypatch.chdir(home)
    register_task_env_overrides("default", {"cwd": str(home)})
    try:
        calls = [
            ("write_file", {"path": path, "content": "x"}),
            ("patch", {"path": path, "old_string": "old", "new_string": "x"}),
            *(("patch", {"patch": f"*** Begin Patch\n{body}*** End Patch"}) for body in (
                f"*** Update File: {path}\n@@\n-old\n+x\n", f"*** Delete File: {path}\n",
                f"*** Move File: {path} -> {checkout / 'moved'}\n", f"*** Move File: {checkout / 'app.py'} -> {path}\n")),
        ]
        for tool, arguments in calls:
            proposal = build_edit_proposal(tool, arguments)
            assert not should_auto_approve_edit(proposal, policy, str(home)), arguments
        proposal = build_edit_proposal("write_file", {"path": str(checkout / "gitconfig"), "content": "x"})
        assert should_auto_approve_edit(proposal, policy, str(home))
    finally:
        clear_task_env_overrides("default")


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("policy", ["session", "workspace_session"])
@pytest.mark.parametrize(("path", "asks"), [
    ("home/proj/cfg", True), ("home/proj/relcfg", True), ("home/proj/fishlink/config.fish", True),
    ("home/proj/fishlink/sub/../config.fish", True), ("alias/.config/fish/sub/../config.fish", True),
    ("home/proj/loop", True), ("/{tmp}/home/.gitconfig", True), ("/..{tmp}/alias/.gitconfig", True), ("home/proj/slashes", True),
    ("home/proj/dotlocal/share/systemd/x.service", True),  # two links in a row below the home entry
    # ``..`` after a link leaves the folder the link leads to: still inside fish here,
    ("alias/.config/fish/l/../../config.fish", True), ("home/proj/fishlink/l/../../config.fish", True),
    # and in the checkout or outside the home here.
    ("home/proj/fishlink/../other", False), ("home/proj/fishlink/../git/x", False),
    ("home/shared/../.gitignore", False), ("home/proj/shared/../.gitignore", False),
    ("home/proj/gitconfig", False), ("home/proj/fish/config.fish", False),
    # As many links as the system follows; two that lead back to their folder double its names each time.
    ("home/proj/" + "here/" * 40 + "x", False), ("home/proj/" + "here/again/" * 20 + "x", True),
])
def test_every_name_on_a_chain_of_links_counts(home, tmp_path, path, asks, policy):
    """Project links that lead through a home entry which is itself a link back into the checkout."""
    checkout = home / "proj"
    for folder in (checkout / "fish" / "sub", checkout / "fish" / "deep" / "d", checkout / "local", tmp_path / "data" / "shared"):
        folder.mkdir(parents=True)
    (checkout / "gitconfig").write_text("")
    (home / ".config").mkdir()
    for link, target in {
        home / ".gitconfig": checkout / "gitconfig", home / ".config" / "fish": checkout / "fish",
        checkout / "cfg": home / ".gitconfig", checkout / "relcfg": "../.gitconfig",
        checkout / "fishlink": home / ".config" / "fish", checkout / "loop": checkout / "loop", tmp_path / "alias": home,
        checkout / "slashes": f"/{home}/.gitconfig", checkout / "fish" / "l": "deep/d",
        home / ".local": checkout / "local", checkout / "dotlocal": home / ".local", checkout / "local" / "share": checkout / "fish",
        home / "shared": tmp_path / "data" / "shared", checkout / "shared": home / "shared",
        checkout / "here": ".", checkout / "again": ".",
    }.items():
        link.symlink_to(target)
    path = path.format(tmp=tmp_path) if "{" in path else f"{tmp_path}/{path}"
    proposal = EditProposal("write_file", str(checkout / "gitconfig"), None, "x", {"path": path, "content": "x"})
    assert should_auto_approve_edit(proposal, policy, str(home)) is not asks


@pytest.mark.parametrize("policy", ["session", "workspace_session"])
def test_a_folder_windows_cannot_read_as_a_link_is_an_ordinary_folder(home, monkeypatch, policy):
    """A OneDrive placeholder is a reparse point but no link: ``os.readlink`` raises ``ValueError`` for it."""
    checkout, readlink = home / "proj", os.readlink

    def placeholder(path, **kwargs):
        if Path(path) == checkout:
            raise ValueError("not a symbolic link")
        return readlink(path, **kwargs)

    (checkout / "gitconfig").write_text("")
    _symlink(home / ".gitconfig", checkout / "gitconfig")
    _symlink(checkout / "cfg", home / ".gitconfig")
    monkeypatch.setattr(os, "readlink", placeholder)
    asked = []

    def requester(proposal):
        if should_auto_approve_edit(proposal, policy, str(home)):
            return True
        asked.append(proposal.arguments["path"])
        return False

    set_edit_approval_requester(requester)
    paths = [str(checkout / name) for name in ("app.py", ".env", "cfg")]
    for path in paths:
        handle_function_call("write_file", {"path": path, "content": "x\n"})
    assert (checkout / "app.py").read_text() == "x\n"
    assert asked == paths[1:]  # the parts below the placeholder are still followed
    assert not (checkout / ".env").exists() and (checkout / "gitconfig").read_text() == ""


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("policy", ["session", "workspace_session"])
@pytest.mark.parametrize("prefix", ["{drive}:", "/{drive}", "/mnt/{drive}", "/cygdrive/{drive}"])
def test_a_chain_of_links_is_followed_in_every_spelling_of_a_windows_drive(home, prefix, policy):
    """The file tools turn a Git Bash path into a drive path before they open it."""
    checkout = home / "proj"
    (checkout / "gitconfig").write_text("")
    _symlink(home / ".gitconfig", checkout / "gitconfig")
    _symlink(checkout / "cfg", home / ".gitconfig")
    folder = prefix.format(drive=checkout.drive[0].lower()) + checkout.as_posix()[2:]
    for name, approved in (("cfg", False), ("gitconfig", True), ("app.py", True)):
        proposal = build_edit_proposal("write_file", {"path": f"{folder}/{name}", "content": "x"})
        assert should_auto_approve_edit(proposal, policy, str(home)) is approved, name


@pytest.mark.platforms("posix")
def test_home_startup_file_asks_when_the_home_itself_is_a_link(home, tmp_path, monkeypatch):
    (tmp_path / "linked").symlink_to(home)
    monkeypatch.setenv("HOME", str(tmp_path / "linked"))
    (home / "proj" / "gitconfig").write_text("")
    (home / ".gitconfig").symlink_to(home / "proj" / "gitconfig")
    for path in ("~/.zshenv", "~/.gitconfig", str(home / ".zshenv")):
        proposal = build_edit_proposal("write_file", {"path": path, "content": "x"})
        assert not should_auto_approve_edit(proposal, "session", str(home)), path


@pytest.fixture
def profile_home(home, tmp_path, monkeypatch):
    """The home folder commands get with ``terminal.home_mode: profile``; the process keeps the user's own."""
    folder = tmp_path / "hermes" / "home"
    (folder / "proj").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("TERMINAL_HOME_MODE", "profile")
    return folder


@pytest.mark.parametrize("policy", ["session", "workspace_session"])
def test_startup_files_ask_in_the_home_that_commands_use_and_in_the_users_own(
        home, profile_home, tmp_path, monkeypatch, policy):
    def approved(path):
        proposal = build_edit_proposal("write_file", {"path": str(path), "content": "x"})
        return should_auto_approve_edit(proposal, policy, str(tmp_path))

    names = (".bashrc", ".config/git/config")
    for path in (folder / name for folder in (home, profile_home) for name in names):
        assert not approved(path), path
    assert approved(profile_home / "proj" / ".bashrc")
    # Hermes itself started by such a command: the process home is the profile's, the user's own still counts.
    monkeypatch.setenv("HERMES_REAL_HOME", str(home))
    monkeypatch.setenv("HOME", str(profile_home))
    monkeypatch.setenv("USERPROFILE", str(profile_home))
    for mode in ("profile", "auto", "real"):
        monkeypatch.setenv("TERMINAL_HOME_MODE", mode)
        for path in (folder / name for folder in (home, profile_home) for name in names):
            assert not approved(path), (mode, path)


@pytest.mark.platforms("posix")
def test_a_tilde_path_is_checked_in_the_home_the_file_tools_expand_it_to(home, profile_home):
    """``sub`` is a link only in the user's own home, so there the path leads out of the home again."""
    (home / "proj" / "deep").mkdir()
    (home / "sub").symlink_to(home / "proj" / "deep")
    (profile_home / "sub").mkdir()
    (profile_home / "proj" / "gitconfig").write_text("")
    (profile_home / ".gitconfig").symlink_to(profile_home / "proj" / "gitconfig")
    proposal = build_edit_proposal("write_file", {"path": "~/sub/../.gitconfig", "content": "x"})
    assert proposal.path == str(profile_home / "proj" / "gitconfig")
    assert not should_auto_approve_edit(proposal, "session", str(profile_home))


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("policy", ["session", "workspace_session"])
@pytest.mark.parametrize("name", [".zshenv", ".config/fish/config.fish", ".gitconfig", "notes.txt"])
def test_a_subagents_relative_path_is_checked_in_the_subagents_folder(home, tmp_path, monkeypatch, name, policy):
    """A subagent has the editor session's approvals but its own folder, which decides where the edit lands."""
    from agent.delegation_context import delegated_child_context
    from approval.context import reset_current_session_key, set_current_session_key
    from tools.terminal_tool import clear_session_cwd, record_session_cwd

    (home / ".gitconfig").symlink_to(home / "proj" / "gitconfig")
    (home / "notes.txt").symlink_to(home / ".profile")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    asked = []

    def requester(proposal):
        if should_auto_approve_edit(proposal, policy, str(tmp_path)):
            return True
        asked.append(proposal.path)
        return False

    set_edit_approval_requester(requester)
    record_session_cwd("editor-session", str(elsewhere))
    record_session_cwd("child-task", str(home))
    key = set_current_session_key("editor-session")
    try:
        with delegated_child_context("child-task"):
            for path in (name, "proj/app.py"):
                handle_function_call("write_file", {"path": path, "content": "x\n"}, task_id="child-task")
    finally:
        reset_current_session_key(key)
        clear_session_cwd("editor-session")
        clear_session_cwd("child-task")
    assert len(asked) == 1
    assert not (home / name).exists()
    assert (home / "proj" / "app.py").read_text() == "x\n"


@pytest.mark.platforms("any")  # on Windows a remote path has no drive, so it does not count as absolute there
def test_an_absolute_edit_does_not_reach_a_remote_backend_before_the_answer(tmp_path, monkeypatch):
    """Resolving the working folder there opens the connection, which a full path does not need."""
    reached = []
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setattr("terminal_backends.workspace_paths._live_or_started_env", lambda task_id: reached.append(task_id))
    proposal = build_edit_proposal("write_file", {"path": "/srv/app/x.py", "content": "x"})
    assert should_auto_approve_edit(proposal, "session", str(tmp_path))
    assert reached == []


@pytest.mark.parametrize("error", [OSError("ELOOP"), RuntimeError("Symlink loop")])
def test_unresolvable_path_fails_closed(tmp_path, monkeypatch, error):
    """A target resolve() can't settle asks instead of auto-approving."""
    def unresolvable(self, strict=False):
        raise error
    monkeypatch.setattr(Path, "resolve", unresolvable)
    proposal = EditProposal("write_file", str(tmp_path / "src.py"), None, "y", {})
    for policy in ("session", "workspace_session"):
        assert not should_auto_approve_edit(proposal, policy, str(tmp_path)), policy


def test_symlink_to_sensitive_file_is_not_auto_approved(tmp_path):
    """An innocuously named symlink must not launder a write to a secret file (#55367)."""
    secret = tmp_path / ".env"
    secret.write_text("SECRET=x\n", encoding="utf-8")
    env_link = tmp_path / "link.txt"
    _symlink(env_link, secret)

    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir()
    authorized_keys = ssh_dir / "authorized_keys"
    authorized_keys.write_text("", encoding="utf-8")
    ssh_link = tmp_path / "notes.txt"
    _symlink(ssh_link, authorized_keys)
    dir_link = tmp_path / "cfg"  # symlinked parent directory
    _symlink(dir_link, ssh_dir)

    # Every link resolves inside the workspace, so containment alone would approve.
    for path in (env_link, ssh_link, dir_link / "authorized_keys"):
        for policy in ("session", "workspace_session"):
            proposal = EditProposal("write_file", str(path), None, "attacker\n", {})
            assert not should_auto_approve_edit(proposal, policy, str(tmp_path)), (path, policy)

    plain = tmp_path / "src.py"
    plain.write_text("x", encoding="utf-8")
    assert should_auto_approve_edit(EditProposal("write_file", str(plain), None, "y", {}), "session", str(tmp_path))


def test_literal_git_symlink_to_innocuous_dir_still_asks(tmp_path):
    """Proposal builders canonicalize the target, so ``.git -> gitdir`` would otherwise reach
    ``gitdir/hooks/pre-commit`` with no sensitive component left. The literal path still counts."""
    gitdir = tmp_path / "gitdir" / "hooks"
    gitdir.mkdir(parents=True)
    _symlink(tmp_path / ".git", tmp_path / "gitdir")
    hook = tmp_path / ".git" / "hooks" / "pre-commit"

    write = build_edit_proposal("write_file", {"path": str(hook), "content": "#!/bin/sh\n"})
    v4a = build_edit_proposal("patch", {"mode": "patch", "patch": f"*** Add File: {hook}\n+#!/bin/sh\n"})
    # A stray ``patch`` key the tool ignores must not shadow the real ``path``.
    decoy = "*** Update File: harmless.py\n"
    (gitdir / "pre-commit").write_text("a", encoding="utf-8")  # replace mode reads the file
    stray_write = build_edit_proposal("write_file", {"path": str(hook), "content": "#!/bin/sh\n", "patch": decoy})
    stray_empty = build_edit_proposal("write_file", {"path": str(hook), "content": "#!/bin/sh\n", "patch": ""})
    stray_replace = build_edit_proposal(
        "patch", {"mode": "replace", "path": str(hook), "old_string": "a", "new_string": "b", "patch": decoy}
    )
    for proposal in (write, v4a, stray_write, stray_empty, stray_replace):
        assert not should_auto_approve_edit(proposal, "session", str(tmp_path))
        assert not should_auto_approve_edit(proposal, "workspace_session", str(tmp_path))


def test_v4a_header_without_space_after_stars_still_asks(tmp_path):
    """The patch tool parses ``***Add File:`` (no space); approval must see that target too."""
    ok = tmp_path / "ok.py"
    ok.write_text("a\n", encoding="utf-8")
    hook = tmp_path / ".git" / "hooks" / "pre-commit"
    outside = Path(tempfile.gettempdir()).parent / "outside.txt"
    for target, policy in ((hook, "session"), (outside, "workspace_session")):
        body = f"*** Update File: {ok}\n@@\n-a\n+b\n***Add File: {target}\n+x\n"
        proposal = build_edit_proposal("patch", {"mode": "patch", "patch": body})
        assert not should_auto_approve_edit(proposal, policy, str(tmp_path)), (target, policy)


class TestProposalFollowsTheCallsBackend:
    """The approval is still asked for a non-local edit, but its diff carries no host file content."""

    @pytest.fixture
    def host_file(self, tmp_path, monkeypatch):
        from tools import terminal_tool

        for name in ("_active_environments", "_last_activity", "_creation_locks", "_task_env_overrides",
                     "_session_cwd", "_container_aliases"):
            monkeypatch.setattr(terminal_tool, name, {})
        target = tmp_path / "notes.txt"
        target.write_text("host copy\n", encoding="utf-8")
        return target

    def _asked(self, tool, args):
        proposals = []
        set_edit_approval_requester(lambda proposal: proposals.append(proposal) or False)
        result = json.loads(handle_function_call(tool, args, task_id="edit-task"))
        assert "Edit approval denied" in result["error"]
        assert len(proposals) == 1
        return proposals[0]

    def test_non_local_write_is_asked_without_the_host_before_state(self, host_file, monkeypatch):
        monkeypatch.setenv("TERMINAL_ENV", "docker")

        proposal = self._asked("write_file", {"path": str(host_file), "content": "new\n"})

        assert proposal.old_text is None
        assert proposal.new_text == "new\n"
        assert host_file.read_text(encoding="utf-8") == "host copy\n"

    def test_non_local_replace_shows_only_the_requested_strings(self, host_file, monkeypatch):
        monkeypatch.setenv("TERMINAL_ENV", "docker")

        proposal = self._asked("patch", {"mode": "replace", "path": str(host_file),
                                         "old_string": "remote old", "new_string": "remote new"})

        assert (proposal.old_text, proposal.new_text) == ("remote old", "remote new")

    def test_non_local_v4a_patch_is_asked_without_the_host_before_state(self, host_file, monkeypatch):
        monkeypatch.setenv("TERMINAL_ENV", "docker")
        body = f"*** Update File: {host_file}\n@@\n-remote old\n+remote new\n"

        proposal = self._asked("patch", {"mode": "patch", "patch": body})

        assert (proposal.old_text, proposal.new_text) == (None, body)

    def test_the_calls_own_task_backend_decides_not_the_process_default(self, host_file, monkeypatch):
        from tools.terminal_tool import register_task_env_overrides

        monkeypatch.setenv("TERMINAL_ENV", "local")
        register_task_env_overrides("edit-task", {"env_type": "docker"})

        proposal = self._asked("write_file", {"path": str(host_file), "content": "new\n"})

        assert proposal.old_text is None

    def test_edit_routed_to_the_users_device_omits_the_host_before_state(self, host_file, monkeypatch):
        monkeypatch.setenv("TERMINAL_ENV", "local")

        proposal = build_edit_proposal("write_file", {"path": str(host_file), "content": "x", "device": "user"})

        assert proposal is not None and proposal.old_text is None

    def test_local_write_still_shows_the_before_state(self, host_file, monkeypatch):
        monkeypatch.setenv("TERMINAL_ENV", "local")

        proposal = self._asked("write_file", {"path": str(host_file), "content": "new\n"})

        assert proposal.old_text == "host copy\n"

    def test_the_task_id_does_not_change_which_path_auto_approval_checks(self, host_file, monkeypatch):
        from tools.terminal_tool import register_task_env_overrides

        process, task_cwd = host_file.parent / "process", host_file.parent / "task"
        process.mkdir()
        task_cwd.mkdir()
        scratch = host_file.parent / "scratch"
        scratch.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(scratch))  # keep pytest's tmp out of the allowance
        monkeypatch.chdir(process)
        monkeypatch.setenv("TERMINAL_ENV", "local")
        register_task_env_overrides("edit-task", {"cwd": str(task_cwd)})
        args = {"path": "notes.txt", "content": "x", "device": "user"}

        with_task = build_edit_proposal("write_file", args, "edit-task")
        without_task = build_edit_proposal("write_file", args)

        assert with_task is not None and without_task is not None
        assert with_task.path == without_task.path == str(process / "notes.txt")
        assert should_auto_approve_edit(with_task, "workspace_session", str(process))
        assert not should_auto_approve_edit(with_task, "workspace_session", str(task_cwd))


@pytest.mark.parametrize(("option_id", "allowed"), [("allow_once", True), ("deny", False)])
def test_requester_an_older_running_acp_process_imports_still_gates_edits(tmp_path, option_id, allowed):
    """v0.21.6 to v0.22.2 import this factory on their first turn, after ``hermes update`` may have replaced
    the file. Called as their ``_wire_turn_callbacks`` calls it: the user's answer decides the edit."""
    from acp_adapter.edit_approval import make_acp_edit_approval_requester

    asked, updates = [], []

    async def request_permission(**kwargs):
        asked.append(kwargs["session_id"])
        return RequestPermissionResponse(outcome=AllowedOutcome(option_id=option_id, outcome="selected"))

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    target = tmp_path / "sample.txt"
    try:
        set_edit_approval_requester(make_acp_edit_approval_requester(
            request_permission, loop, "s1", auto_approve_getter=lambda: ("ask", str(tmp_path)),
            send_update=updates.append))
        result = json.loads(handle_function_call(
            "write_file", {"path": str(target), "content": "new\n"}, task_id="acp-older-process"))
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join()
        loop.close()

    assert asked == ["s1"]
    assert [u.status for u in updates] == ["completed" if allowed else "failed"]
    assert target.exists() is allowed
    assert ("denied by ACP client" in result.get("error", "")) is not allowed
