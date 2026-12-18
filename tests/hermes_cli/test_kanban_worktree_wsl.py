"""Windows-to-WSL worktree lifecycle (Refs #143249)."""

from dataclasses import replace
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from uuid import uuid4

import pytest

from hermes_cli import kanban_db_workspace as workspace
from hermes_cli import kanban_db as kb
from hermes_cli import _wsl_workspace_git as wsl
from hermes_cli.kanban_db_connect import connect
from hermes_cli.worktree_ops import _worktree_has_unpushed_commits, _worktree_is_dirty



def _run(argv):
    return subprocess.run(argv, capture_output=True, stdin=subprocess.DEVNULL, timeout=45, check=False)


@pytest.fixture
def wsl_repo():
    exe = shutil.which("wsl.exe")
    if not exe:
        pytest.skip("wsl.exe not available")
    listed = _run([exe, "--list", "--verbose"])
    if listed.returncode:
        pytest.skip("no available WSL distribution")
    rows = listed.stdout.decode("utf-16-le").lstrip("\ufeff").splitlines()
    for row in rows:
        fields = row.strip().lstrip("* ").rsplit(None, 2)
        if len(fields) == 3 and fields[2] == "2":
            distro = fields[0]
            prefix = [exe, "-d", distro, "--exec"]
            made = _run([*prefix, "/usr/bin/mktemp", "-d", "/tmp/hermes-wsl-worktree.XXXXXXXX"])
            if made.returncode == 0:
                break
    else:
        pytest.skip("no usable WSL2 distribution")
    root = made.stdout.decode().strip()
    assert root.startswith("/tmp/hermes-wsl-worktree.")
    repo = root + "/-repo é with space"

    def linux(*args):
        result = _run([*prefix, *args])
        assert result.returncode == 0, (result.returncode, result.stderr)
        return result.stdout.decode("utf-8")

    def git(*args, cwd=repo):
        return linux("/usr/bin/env", "-i", "PATH=/usr/bin:/bin", "GIT_CONFIG_NOSYSTEM=1",
                     "GIT_CONFIG_GLOBAL=/dev/null", "/usr/bin/git", "-C", cwd, *args)

    try:
        version = _run([*prefix, "/usr/bin/git", "--version"])
        if version.returncode:
            pytest.skip("native Git is not installed in the WSL distribution")
        linux("/usr/bin/mkdir", "--", repo)
        git("init", "-b", "main")
        git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
            "commit", "--allow-empty", "-m", "initial")
        yield git, linux, repo, Path(f"//wsl.localhost/{distro}{repo}")
    finally:
        linux("/usr/bin/rm", "-rf", "--", root)
        linux("/usr/bin/test", "!", "-e", root)


def _task(workspace_path):
    kb.init_db()
    with connect() as conn:
        task_id = kb.create_task(conn, title="WSL worktree", workspace_kind="worktree", workspace_path=workspace_path)
        task = kb.get_task(conn, task_id)
    assert task is not None
    return task


@pytest.mark.platforms("windows")
def test_wsl_worktree_lifecycle(wsl_repo):
    git, _, repo, unc = wsl_repo
    task = _task(str(unc))
    tree = workspace.resolve_workspace(task)
    tree_posix = f"{repo}/.worktrees/{task.id}"
    pointer = (tree / ".git").read_text(encoding="utf-8").strip()
    backlink = (unc / ".git" / "worktrees" / task.id / "gitdir").read_text(encoding="utf-8").strip()
    assert git("status", "--porcelain", cwd=tree_posix) == ""
    assert pointer == f"gitdir: {repo}/.git/worktrees/{task.id}"
    assert backlink == f"{tree_posix}/.git"
    assert workspace.resolve_workspace(replace(task, workspace_path=str(tree))) == tree
    assert workspace._is_linked_worktree_checkout(tree)
    assert workspace._git_common_dir(tree) == unc / ".git"
    assert workspace._git_current_branch(tree) == f"wt/{task.id}"
    assert not _worktree_is_dirty(str(tree), unc)
    git("update-ref", "refs/remotes/fixture/main", "HEAD")
    extra = tree / "untracked"
    extra.touch()
    assert _worktree_is_dirty(str(tree), unc)
    workspace._cleanup_worktree_workspace(task.id, str(tree))
    assert tree.exists()
    extra.unlink()
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "commit", "--allow-empty", "-m", "task work", cwd=tree_posix)
    assert _worktree_has_unpushed_commits(str(tree))
    workspace._cleanup_worktree_workspace(task.id, str(tree))
    assert tree.exists()
    git("update-ref", "refs/remotes/fixture/main", f"wt/{task.id}")
    assert not _worktree_has_unpushed_commits(str(tree))
    workspace._cleanup_worktree_workspace(task.id, str(tree))
    assert not tree.exists()
    assert not workspace._git_branch_exists(unc, f"wt/{task.id}")


@pytest.mark.platforms("windows")
def test_board_default_workspace_disables_checkout_and_cleanup_helpers(wsl_repo, monkeypatch):
    git, linux, repo, unc = wsl_repo
    (unc / ".gitattributes").write_bytes(b"payload filter=fixture\n")
    (unc / "payload").write_bytes(b"unchanged\n")
    git("add", ".gitattributes", "payload")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "fixture")
    git("update-ref", "refs/remotes/fixture/main", "HEAD")

    git("config", "core.hooksPath", f"{repo}/.git/hooks")
    helper = unc / ".git" / "hooks" / "post-checkout"
    marker = unc / ".git" / "callback-ran"
    helper.write_bytes(f"#!/bin/sh\n/usr/bin/touch -- {shlex.quote(repo + '/.git/callback-ran')}\n".encode())
    native_helper = f"{repo}/.git/hooks/post-checkout"
    linux("/usr/bin/chmod", "+x", native_helper)
    git("config", "core.fsmonitor", shlex.quote(native_helper))
    git("config", "filter.fixture.clean", shlex.quote(native_helper))
    git("config", "filter.fixture.smudge", shlex.quote(native_helper))
    git("config", "filter.fixture.required", "true")

    alias = unc.as_posix().replace("wsl.localhost", "WSL$", 1)
    monkeypatch.setattr(kb, "read_board_metadata", lambda _: {"default_workdir": alias})
    task = _task(None)
    tree = workspace.resolve_workspace(task, board="fixture")
    assert (tree / "payload").read_bytes() == b"unchanged\n"
    assert not marker.exists()
    # Force a stat change without changing contents, so cleanup tests the clean-filter path.
    os.utime(tree / "payload", (1, 1))
    workspace._cleanup_worktree_workspace(task.id, str(tree))
    assert not tree.exists()
    assert not marker.exists()


@pytest.mark.parametrize("prefix", [r"\\wsl.localhost\LabDistro", r"\\WSL$\LabDistro",
                                   "//WSL.LOCALHOST/LabDistro", "//wsl$/LabDistro"])
def test_wsl_unc_roundtrip(prefix):
    sep = "/" if prefix.startswith("//") else "\\"
    path = wsl.parse_wsl_unc(f"{prefix}{sep}-project space{sep}树")
    assert path is not None and path.posix == "/-project space/树"
    assert wsl.parse_wsl_unc(path.unc(path.posix)) == path


@pytest.mark.platforms("windows")
def test_refuses_cross_distro_before_creating_directory():
    with pytest.raises(ValueError, match="same WSL distribution"):
        workspace._ensure_git_worktree(Path("//wsl$/one/repo"), Path("//wsl.localhost/two/tree"), "wt/task")


@pytest.mark.platforms("windows")
def test_missing_launcher_does_not_fall_back(tmp_path, monkeypatch):
    monkeypatch.setattr(wsl, "system_tool", lambda _: str(tmp_path / "missing.exe"))
    with pytest.raises(RuntimeError, match=r"requires wsl\.exe"):
        workspace._git_toplevel(Path("//wsl$/LabDistro/repo"))


def _unexpected_windows_git(*args, **kwargs):
    pytest.fail("WSL UNC must not fall back to Windows Git")


def _unexpected_wsl_launch():
    pytest.fail("this path must not launch WSL")


@pytest.mark.parametrize("unc", ["//wsl.localhost", "//wsl$/", "//wsl$//repo", "//WSL.LOCALHOST/-distro/repo",
                                 "//WSL$/../repo", "//wsl$/ /repo", "//?/UNC/WSL.LOCALHOST/"])
@pytest.mark.platforms("windows")
def test_invalid_wsl_unc_is_rejected_before_git_routing(monkeypatch, unc):
    monkeypatch.setattr(kb, "_git_out", _unexpected_windows_git)
    monkeypatch.setattr(wsl, "_launcher", _unexpected_wsl_launch)
    with pytest.raises(ValueError, match="WSL distribution name"):
        workspace._git_toplevel(Path(unc))


@pytest.mark.parametrize("unc", ["//WSL.LOCALHOST/-distro/repo", "//wsl.localhost", "//wsl$/"])
@pytest.mark.platforms("windows")
def test_resolve_workspace_rejects_malformed_wsl_path(monkeypatch, unc):
    monkeypatch.setattr(kb, "_git_out", _unexpected_windows_git)
    monkeypatch.setattr(wsl, "_launcher", _unexpected_wsl_launch)
    task = replace(_task(None), workspace_path=unc)
    with pytest.raises(ValueError, match="WSL distribution name"):
        workspace.resolve_workspace(task)


@pytest.mark.parametrize(("returncode", "stdout", "message"), [
    (1, b"", "Native Git is unavailable"),
    (1, "发行版未注册\r\nWsl/Service/WSL_E_DISTRO_NOT_FOUND".encode("utf-16-le"),
     "Native Git is unavailable.*WSL_E_DISTRO_NOT_FOUND"),
    (1, b"Distribution unavailable: \xff", "Native Git is unavailable.*Distribution unavailable"),
    (0, b"git version 2.30.0\n", "requires a Git version"),
])
@pytest.mark.platforms("windows")
def test_failed_version_gate_never_runs_repository_git(monkeypatch, returncode, stdout, message):
    monkeypatch.setattr(kb, "_git_out", _unexpected_windows_git)
    monkeypatch.setattr(wsl, "_launcher", lambda: "wsl.exe")

    def probe(argv, **kwargs):
        assert argv[-1] == "--version"
        return subprocess.CompletedProcess(argv, returncode, stdout, b"")

    monkeypatch.setattr(wsl, "bounded_probe_run", probe)
    with pytest.raises(RuntimeError, match=message):
        workspace._git_toplevel(Path("//wsl$/LabDistro/repo"))


@pytest.mark.platforms("windows")
def test_unregistered_distro_reports_live_launcher_error(monkeypatch):
    if not shutil.which("wsl.exe"):
        pytest.skip("wsl.exe not available")
    monkeypatch.setattr(kb, "_git_out", _unexpected_windows_git)
    distro = f"Hermes-Test-{uuid4().hex}"
    with pytest.raises(RuntimeError, match=f"Native Git is unavailable.*{distro}"):
        workspace._git_toplevel(Path(f"//wsl.localhost/{distro}/tmp"))


@pytest.mark.platforms("windows")
def test_resolve_workspace_reports_unregistered_wsl_distro(monkeypatch):
    if not shutil.which("wsl.exe"):
        pytest.skip("wsl.exe not available")
    monkeypatch.setattr(kb, "_git_out", _unexpected_windows_git)
    unc = f"//wsl.localhost/Hermes-Test-{uuid4().hex}/tmp"
    task = replace(_task(None), workspace_path=unc)
    with pytest.raises(RuntimeError, match=r"Native Git is unavailable.*WSL_E_DISTRO_NOT_FOUND"):
        workspace.resolve_workspace(task)


@pytest.mark.parametrize("returncode", [0, 128], ids=["success", "failure"])
@pytest.mark.platforms("windows")
def test_only_successful_git_stdout_is_protocol_output(monkeypatch, returncode):
    monkeypatch.setattr(kb, "_git_out", _unexpected_windows_git)
    monkeypatch.setattr(wsl, "_launcher", lambda: "wsl.exe")

    def probe(argv, **kwargs):
        if argv[-1] == "--version":
            return subprocess.CompletedProcess(argv, 0, b"git version 2.53.0\n", b"")
        return subprocess.CompletedProcess(argv, returncode, b"invalid UTF-8: \xff", b"")

    monkeypatch.setattr(wsl, "bounded_probe_run", probe)
    path = Path("//wsl$/LabDistro/repo")
    if returncode:
        assert workspace._git_toplevel(path) is None
    else:
        with pytest.raises(RuntimeError, match="unrepresentable output"):
            workspace._git_toplevel(path)


@pytest.mark.platforms("windows")
def test_smb_unc_uses_native_path_probe(monkeypatch):
    path = Path("//server/share/repo")
    monkeypatch.setattr(wsl, "_launcher", _unexpected_wsl_launch)
    monkeypatch.setattr(kb, "_git_out", lambda cwd, *args: str(cwd) if args == ("rev-parse", "--show-toplevel") else None)
    assert wsl.wsl_path(path) is None
    assert workspace._git_toplevel(path) == path


def test_linux_git_argv_has_isolated_environment_and_literal_arguments():
    path = '/-repo é with "quotes"'
    args = wsl._git_argv("wsl.exe", "Lab Distro", ["-C", path, "status"], {"core.hooksPath": "/dev/null"}, 5)
    assert args[:8] == ["wsl.exe", "-d", "Lab Distro", "--cd", "/", "--exec", "/usr/bin/env", "-i"]
    assert args[-4:] == ["/usr/bin/git", "-C", path, "status"]
    assert {"GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL=/dev/null", "GIT_CONFIG_COUNT=1",
            "GIT_CONFIG_KEY_0=core.hooksPath", "GIT_CONFIG_VALUE_0=/dev/null",
            "GIT_TERMINAL_PROMPT=0", "GIT_NO_LAZY_FETCH=1", "GIT_ALLOW_PROTOCOL="} <= set(args)
