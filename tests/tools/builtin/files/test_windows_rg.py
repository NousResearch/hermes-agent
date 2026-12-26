"""Windows local search must keep Git Bash's answers and respect backend boundaries."""

import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from terminal_backends.environment import shell_state_scope
from terminal_backends.local import LocalEnvironment
from tools import terminal_tool
from tools.builtin.files import native, operations, search
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.tool import clear_file_ops_cache
from tools.builtin.files.tracking import notify_other_tool_call
from tools.registry import registry

pytestmark = pytest.mark.platforms("windows")


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    rg = search._bundled_rg() or shutil.which("rg")
    if not rg:
        pytest.skip("ripgrep unavailable")
    root = tmp_path / "project's files"
    root.mkdir()
    (root / "example.txt").write_bytes("one\r\nλ needle 1\r\nneedle 2\nlast".encode())
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ", raising=False)
    monkeypatch.delenv("RIPGREP_CONFIG_PATH", raising=False)
    monkeypatch.setattr(search, "_bundled_rg", lambda: rg.replace("\\", "/"))
    monkeypatch.setattr(operations, "_bundled_rg", search._bundled_rg)
    env = LocalEnvironment(cwd=str(root), persistent=False)
    try:
        yield root, env
    finally:
        env.cleanup()


def test_registry_content_uses_no_shell_and_preserves_results(workspace, monkeypatch):
    root, env = workspace
    (root / ".env").write_text("needle synthetic", encoding="utf-8")
    task = "windows-search"
    monkeypatch.setitem(
        terminal_tool._active_environments,
        terminal_tool._resolve_container_task_id(task),
        env,
    )
    terminal_tool.record_session_cwd(task, str(root))

    def run():
        results = []
        for arguments in (
            {"pattern": r"\bneedle\b", "path": "."},
            {"pattern": "needle", "output_mode": "files_only"},
            {"pattern": "needle", "output_mode": "count"},
            {
                "pattern": "needle",
                "file_glob": "*.txt",
                "context": 1,
                "limit": 1,
                "offset": 1,
            },
            {"pattern": "no_such_match"},
            {"pattern": "["},
        ):
            notify_other_tool_call(task)
            raw = registry.dispatch(
                "search_files", {"path": str(root), **arguments}, task_id=task
            )
            assert isinstance(raw, str)
            results.append(json.loads(raw))
        return results

    try:
        with patch.object(env, "execute", wraps=env.execute) as shell:
            monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
            expected = run()
            assert shell.called
            assert expected[0]["total_count"] == 2
            assert "synthetic" not in json.dumps(expected)
            assert expected[-1].get("error")
            shell.reset_mock()
            monkeypatch.delenv("HERMES_NATIVE_FILE_READ")
            assert run() == expected
            shell.assert_not_called()
    finally:
        clear_file_ops_cache(task)
        terminal_tool.clear_session_cwd(task)


def test_filename_search_uses_managed_binary(workspace, monkeypatch):
    root, env = workspace
    ops = ShellFileOperations(env)
    msys = "/" + root.drive[0].lower() + root.as_posix()[2:]
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
    expected = ops.search("*.txt", msys, target="files")
    assert expected.files and not expected.error
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ")
    with patch.object(
        ops.searcher, "_run_rg_native", wraps=ops.searcher._run_rg_native
    ) as native:
        assert ops.search("*.txt", msys, target="files").to_dict() == expected.to_dict()
        native.assert_called_once()


@pytest.fixture
def folders(workspace):
    """Folders of distinct ages: nested, hidden, linked by a junction, and named in Arabic."""
    root, env = workspace
    for age, name in enumerate(["pkg/needle_a", "pkg/deep/needle_b/needle_c", ".hidden/needle_h", "needle مجلد", "plain"]):
        (root / name).mkdir(parents=True)
        (root / name / "needle.txt").write_text("x", encoding="utf-8")
        for path in (root / name / "needle.txt", root / name):
            os.utime(path, (1_700_000_000 + age * 100 + path.is_dir(),) * 2)
    os.utime(root / "pkg/deep/needle_b", (1_700_000_900,) * 2)
    link = root / "needle_link"
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(root / "pkg")], check=True, capture_output=True, timeout=30)
    yield root, env
    link.rmdir()


@pytest.mark.parametrize("pattern, below", [
    ("*needle*", ""), ("*needle*", "pkg"), ("*needle*", ".hidden"), ("needle_?", ""), ("NEEDLE*", ""), ("**/needle_b", ""), ("*", "")])
def test_filename_search_lists_folders_without_a_shell(folders, monkeypatch, pattern, below):
    root, env = folders
    ops = ShellFileOperations(env)
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
    expected = ops.search(pattern, str(root / below), target="files").to_dict()
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ")
    with patch.object(env, "execute", wraps=env.execute) as shell:
        assert ops.search(pattern, str(root / below), target="files").to_dict() == expected
        shell.assert_not_called()


def test_bracket_pattern_keeps_the_shell(folders, monkeypatch):
    root, env = folders
    ops = ShellFileOperations(env)
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
    expected = ops.search("needle_[ab]", str(root), target="files").to_dict()
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ")
    assert ops.search("needle_[ab]", str(root), target="files").to_dict() == expected
    assert native.find_directories(str(root), "/x", "needle_[ab]", lambda: False) is None


def test_a_folder_that_vanishes_during_the_walk_keeps_its_neighbours(tmp_path, monkeypatch):
    for name in ("one", "gone", "two"):
        (tmp_path / "work" / name).mkdir(parents=True)
    lstat = os.lstat

    def vanished(path, *args, **kwargs):
        if os.fspath(path).endswith("gone"):
            raise FileNotFoundError(path)
        return lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", vanished)
    assert sorted(native.find_directories(str(tmp_path / "work"), "/x", "*", lambda: False)) == ["/x/one", "/x/two"]


def test_git_is_only_skipped_where_no_repository_can_be(workspace, monkeypatch):
    root, env = workspace
    searcher = ShellFileOperations(env).searcher
    env.execute("true")  # the answer needs the shell's snapshot
    assert searcher._windows_root_outside_git(str(root))
    snapshot = root.parent / "shell.sh"
    snapshot.write_text("export GIT_DIR='/c/elsewhere/.git'\n", encoding="utf-8")
    with monkeypatch.context() as ctx:
        ctx.setattr(env, "_snapshot_path", str(snapshot))
        assert not searcher._windows_root_outside_git(str(root))
    with monkeypatch.context() as ctx:
        ctx.setitem(env.env, "GIT_DIR", r"C:\elsewhere\.git")
        assert not searcher._windows_root_outside_git(str(root))
    (root / "sub").mkdir()
    (root / ".git").write_text("gitdir: elsewhere", encoding="utf-8")  # a linked worktree's marker is a file
    assert not searcher._windows_root_outside_git(str(root / "sub"))


def test_folder_walk_stops_and_reports_its_time_limit(folders, monkeypatch):
    root, env = folders
    searcher = ShellFileOperations(env).searcher
    assert native.find_directories(str(root), "/x", "*", stop=lambda: True) == []
    start = [0.0]  # then half a minute later for every other reading, in this module only
    monkeypatch.setattr(search, "time", SimpleNamespace(monotonic=lambda: start.pop() if start else 31.0))
    assert searcher._search_directories_with_find("*needle*", str(root), 50) == ([], "search_timeout")


def test_shell_configuration_and_unmanaged_binary_stay_on_shell(workspace, monkeypatch):
    root, env = workspace
    ops = ShellFileOperations(env)
    with patch.object(
        ops.searcher,
        "_run_rg_native",
        side_effect=AssertionError("unexpected host search"),
    ):
        with shell_state_scope(("child",)):
            assert ops.search("needle", str(root)).total_count == 2
        with monkeypatch.context() as ctx:
            ctx.setitem(env.env, "RIPGREP_CONFIG_PATH", "")
            assert ops.search("needle", str(root)).total_count == 2
        snapshot = root.parent / "shell.sh"
        snapshot.write_text(
            "export RIPGREP_CONFIG_PATH='custom.conf'", encoding="utf-8"
        )
        with monkeypatch.context() as ctx:
            ctx.setattr(env, "_snapshot_path", str(snapshot))
            assert search._windows_rg_env(env, str(root)) is None
        monkeypatch.setattr(search, "_bundled_rg", lambda: None)
        assert ops.search("needle", str(root)).total_count == 2


def test_confined_and_ambiguous_roots_do_not_use_host(workspace, monkeypatch):
    root, env = workspace
    ops = ShellFileOperations(env)
    rg = ops.shell.resolve_command("rg")
    assert rg is not None
    for path in (
        r"C:relative",
        r"C:\NUL",
        r"\\server\share",
        r"C:\file:stream",
        "/tmp/example",
    ):
        assert search._windows_root(path, str(root)) is None
    monkeypatch.setattr(env, "uses_host_filesystem", False)
    with patch.object(
        env, "execute", return_value={"output": "not_found", "returncode": 0}
    ) as remote:
        assert ops.searcher._path_exists_probe(str(root)).stdout == "not_found"
        ops.searcher._run_rg_bounded(
            [
                ops.shell.quote_native(rg),
                "--files",
                "--",
                ops.shell.quote_native(str(root)),
            ],
            5,
            30,
        )
        assert remote.call_count == 2


def test_output_budget_never_returns_a_partial_row_as_a_match(workspace, monkeypatch):
    root, env = workspace
    monkeypatch.setattr(search, "_WINDOWS_RG_STDOUT_BYTES", 12)
    result = ShellFileOperations(env).search("needle", str(root))
    assert (
        result.limit_reason == "output_limit"
        and result.truncated
        and not result.matches
    )


@pytest.mark.parametrize("interrupt", [False, True])
def test_silent_child_is_reaped_on_timeout_or_interrupt(
    workspace, monkeypatch, interrupt
):
    root, env = workspace
    ops = ShellFileOperations(env)
    children = []
    start = subprocess.Popen

    def spawn(*args, **kwargs):
        assert kwargs["creationflags"] & subprocess.CREATE_NO_WINDOW
        proc = start(*args, **kwargs)
        children.append(proc)
        return proc

    monkeypatch.setattr(search.tool_interrupt, "is_interrupted", lambda: interrupt)
    args = [sys.executable, "-c", "import time; time.sleep(15)"]
    with patch.object(search.subprocess, "Popen", spawn):
        result = ops.searcher._run_rg_native(
            [], 10, timeout=1, windows=(args, str(root), dict(env.env))
        )
    assert result.exit_code == (130 if interrupt else 124)
    assert len(children) == 1 and children[0].poll() is not None


def test_windows_rg_env_checks_snapshot_ignore_exports(tmp_path, monkeypatch):
    """P2: snapshot exports like XDG_CONFIG_HOME or mismatched HOME fall back to Git Bash,
    while equivalent /c/... and C:\\... HOME spellings keep the direct path enabled."""
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    snap = tmp_path / "snap.sh"
    home_win = str(tmp_path / "userhome")
    drive = home_win[0].lower()
    home_msys = f"/{drive}/{home_win[3:].replace(chr(92), '/')}"

    class StubEnv:
        _snapshot_ready = True
        _snapshot_path = str(snap)
        env = {"USERPROFILE": home_win}

    # Matching MSYS HOME == Windows USERPROFILE keeps the direct fast path.
    snap.write_text(f'declare -x HOME="{home_msys}"\n', encoding="utf-8")
    assert search._windows_rg_env(StubEnv(), str(tmp_path)) is not None

    # Divergent XDG_CONFIG_HOME in snapshot falls back to Git Bash.
    snap.write_text(f'declare -x HOME="{home_msys}"\nexport XDG_CONFIG_HOME="{home_msys}/xdg"\n', encoding="utf-8")
    assert search._windows_rg_env(StubEnv(), str(tmp_path)) is None

    # Divergent HOME in snapshot falls back to Git Bash.
    snap.write_text('declare -x HOME="/c/other/home"\n', encoding="utf-8")
    assert search._windows_rg_env(StubEnv(), str(tmp_path)) is None
