"""macOS TCC-safe behavior for broad file searches."""

from pathlib import Path

import pytest

from tools import file_operations
from tools.environments.local import LocalEnvironment
from tools.file_operations import ShellFileOperations
from tools.file_operations_search import _macos_protected_search_exclusions


class RecordingEnvironment:
    def __init__(self, cwd):
        self.cwd = str(cwd)
        self.commands = []
        self.cwds = []

    def execute(self, command, cwd=None, **kwargs):
        self.commands.append(command)
        self.cwds.append(cwd)
        if command.startswith("test -e"):
            return {"output": "exists\n", "returncode": 0}
        if command.startswith("command -v"):
            return {"output": "yes\n", "returncode": 0}
        return {"output": "", "returncode": 1}


PROTECTED_NAMES = {
    "Desktop",
    "Documents",
    "Downloads",
    "Library",
    "Movies",
    "Music",
    "Pictures",
}


def _rg_files_commands(commands):
    return [command for command in commands if "--files" in command]


def test_broad_home_search_excludes_macos_protected_folders(tmp_path):
    home = tmp_path / "Users" / "alice"

    exclusions = _macos_protected_search_exclusions(
        str(home), cwd=str(tmp_path), home=str(home), platform="darwin"
    )

    assert {Path(item).parts[0] for item in exclusions} == PROTECTED_NAMES


def test_explicit_protected_folder_search_is_not_excluded(tmp_path):
    home = tmp_path / "Users" / "alice"

    exclusions = _macos_protected_search_exclusions(
        str(home / "Downloads"), cwd=str(tmp_path), home=str(home), platform="darwin"
    )

    assert exclusions == []


def test_non_macos_search_has_no_implicit_exclusions(tmp_path):
    home = tmp_path / "home" / "alice"

    exclusions = _macos_protected_search_exclusions(
        str(home), cwd=str(tmp_path), home=str(home), platform="linux"
    )

    assert exclusions == []


@pytest.mark.platforms("macos")
def test_grep_pruned_search_still_finds_nested_protected_names(tmp_path, monkeypatch):
    """A repo-internal directory literally named 'Downloads' must still be
    searched by the pruned grep path — the exact regression --exclude-dir had."""
    home = tmp_path / "Users" / "alice"
    project = home / "work" / "repo" / "Downloads"
    project.mkdir(parents=True)
    (project / "notes.txt").write_text("needle here\n")
    protected = home / "Downloads"
    protected.mkdir()
    (protected / "secret.txt").write_text("needle protected\n")
    monkeypatch.setattr(file_operations, "_HOME", str(home))
    ops = ShellFileOperations(LocalEnvironment(cwd=str(home)))
    monkeypatch.setattr(ops, "_has_command", lambda command: command == "grep")

    result = ops.search("needle", path=str(home), target="content")

    matched_paths = [m.path for m in (result.matches or [])]
    assert any("work/repo/Downloads/notes.txt" in p for p in matched_paths)
    assert not any(str(protected / "secret.txt") in p for p in matched_paths)


@pytest.mark.platforms("macos")
def test_remote_backend_never_prunes(tmp_path, monkeypatch):
    """Non-local environments get no exclusions: platform facts describe the
    controller, not the execution host (macOS controller + Linux SSH backend
    must not prune the remote's Downloads)."""
    home = tmp_path / "Users" / "alice"
    home.mkdir(parents=True)
    env = RecordingEnvironment(home)
    env.is_local = False  # remote/container-shaped backend
    ops = ShellFileOperations(env)
    monkeypatch.setattr(file_operations, "_HOME", str(home))

    result = ops.search("*.txt", path=str(home), target="files")

    rg_command = _rg_files_commands(env.commands)[0]
    assert "!Downloads/**" not in rg_command
    assert result.warning is None


@pytest.mark.platforms("macos")
def test_rg_multi_root_scopes_protected_globs_and_restores_absolute_paths(monkeypatch):
    env = RecordingEnvironment("/")
    ops = ShellFileOperations(env)
    monkeypatch.setattr(file_operations, "_HOME", "/Users/alice")

    def execute(command, cwd=None, **kwargs):
        env.commands.append(command)
        env.cwds.append(cwd)
        if command.startswith("test -e"):
            output = "not_found\n" if "'/Users/alice /repo'" in command else "exists\n"
            return {"output": output, "returncode": 0}
        if command.startswith("command -v rg"):
            return {"output": "/usr/bin/rg\n", "returncode": 0}
        if "--version" in command:
            return {"output": "ripgrep 14.1.1\n", "returncode": 0}
        if "--files" in command:
            return {
                "output": "repo/Downloads/visible.txt\nUsers/alice/safe.txt\n",
                "returncode": 0,
            }
        raise AssertionError(command)

    env.execute = execute
    result = ops.search(
        "*.txt", path="/Users/alice /repo", target="files", order="modified"
    )

    commands = _rg_files_commands(env.commands)
    assert len(commands) == 1
    command = commands[0]
    # Run from the common ancestor as the exec cwd: a ``cd`` in the command
    # would move the session cwd.
    assert env.cwds[env.commands.index(command)] == "/"
    assert " cd " not in command
    assert "--sortr=modified" in command
    assert "'!Users/alice/Downloads/**'" in command
    assert "'!repo/Downloads/**'" not in command
    assert "'Users/alice' 'repo'" in command
    assert result.files == [
        "/repo/Downloads/visible.txt",
        "/Users/alice/safe.txt",
    ]


@pytest.mark.platforms("macos")
def test_rg_scoped_multi_root_terminates_options_before_dash_prefixed_root(monkeypatch):
    env = RecordingEnvironment("/Users/alice")
    ops = ShellFileOperations(env)
    monkeypatch.setattr(file_operations, "_HOME", "/Users/alice")

    def execute(command, cwd=None, **kwargs):
        env.commands.append(command)
        env.cwds.append(cwd)
        if command.startswith("test -e"):
            output = "not_found\n" if "'., --version'" in command else "exists\n"
            return {"output": output, "returncode": 0}
        if command.startswith("command -v rg"):
            return {"output": "/usr/bin/rg\n", "returncode": 0}
        if "--files" in command:
            return {"output": "", "returncode": 0}
        raise AssertionError(command)

    env.execute = execute
    result = ops.search("*.txt", path="., --version", target="files")

    command = _rg_files_commands(env.commands)[0]
    assert env.cwds[env.commands.index(command)] == "/Users/alice"
    assert " -- '.' '--version'" in command
    assert result.error is None


@pytest.mark.platforms("macos")
def test_real_ripgrep_does_not_descend_into_protected_folder(tmp_path, monkeypatch):
    home = tmp_path / "Users" / "alice"
    safe = home / "safe"
    protected = home / "Downloads"
    safe.mkdir(parents=True)
    protected.mkdir()
    (safe / "visible.txt").write_text("needle")
    (protected / "protected.txt").write_text("needle")
    monkeypatch.setattr(file_operations, "_HOME", str(home))
    ops = ShellFileOperations(LocalEnvironment(cwd=str(home)))

    result = ops.search("needle", path=str(home), target="content")

    paths = [match.path for match in result.matches]
    assert any("visible.txt" in path for path in paths)
    assert all("protected.txt" not in path for path in paths)


def _home_with_protected_needle(tmp_path):
    home = tmp_path / "Users" / "alice"
    (home / "safe").mkdir(parents=True)
    (home / "Library").mkdir()
    (home / "safe" / "visible.txt").write_text("needle")
    (home / "Library" / "protected.txt").write_text("needle")
    elsewhere = tmp_path / "workspace"
    elsewhere.mkdir()
    return home, elsewhere


@pytest.mark.platforms("macos")
def test_real_ripgrep_prunes_protected_folder_when_cwd_is_not_the_root(tmp_path, monkeypatch):
    """rg anchors --glob to its process cwd, not the search root: a worker whose
    cwd is its own workspace must still never walk ~/Library (TCC prompt)."""
    home, elsewhere = _home_with_protected_needle(tmp_path)
    monkeypatch.setattr(file_operations, "_HOME", str(home))
    ops = ShellFileOperations(LocalEnvironment(cwd=str(elsewhere)))

    for output_mode in ("content", "files_only"):
        result = ops.search("needle", path=str(home), target="content", output_mode=output_mode)
        paths = [match.path for match in result.matches] or list(result.files)
        assert paths == [str(home / "safe" / "visible.txt")], (output_mode, paths)


@pytest.mark.platforms("macos")
def test_real_ripgrep_file_search_prunes_protected_folder_when_cwd_is_not_the_root(tmp_path, monkeypatch):
    home, elsewhere = _home_with_protected_needle(tmp_path)
    monkeypatch.setattr(file_operations, "_HOME", str(home))
    ops = ShellFileOperations(LocalEnvironment(cwd=str(elsewhere)))

    result = ops.search("*.txt", path=str(home), target="files")

    assert result.files == [str(home / "safe" / "visible.txt")]


@pytest.mark.platforms("macos")
def test_zero_match_probe_does_not_descend_into_protected_folder(tmp_path, monkeypatch):
    """A 0-hit search at $HOME runs steering probes (-i, --hidden --no-ignore);
    they must keep the same protected-folder pruning as the search itself."""
    home, elsewhere = _home_with_protected_needle(tmp_path)
    (home / "safe" / "visible.txt").write_text("nothing here")
    monkeypatch.setattr(file_operations, "_HOME", str(home))

    for cwd in (home, elsewhere):
        ops = ShellFileOperations(LocalEnvironment(cwd=str(cwd)))
        result = ops.search("NEEDLE", path=str(home), target="content")
        assert result.total_count == 0
        assert "protected.txt" not in (result.warning or ""), (cwd, result.warning)


@pytest.mark.platforms("macos")
def test_file_search_directory_supplement_does_not_descend_into_protected_folder(tmp_path, monkeypatch):
    """rg --files is supplemented by a find for matching directories; that find
    must prune the protected folders too."""
    home, _elsewhere = _home_with_protected_needle(tmp_path)
    (home / "Library" / "matchdir").mkdir()
    (home / "safe" / "matchdir").mkdir()
    monkeypatch.setattr(file_operations, "_HOME", str(home))
    ops = ShellFileOperations(LocalEnvironment(cwd=str(home)))

    result = ops.search("matchdir", path=str(home), target="files")

    assert result.files == [str(home / "safe" / "matchdir")]


@pytest.mark.platforms("macos")
def test_shell_lane_runs_rg_from_the_root_when_pruning(monkeypatch):
    """Non-native (shell) transport: the protected globs only bind when rg runs
    from the root, so rg gets the root as its exec cwd and ``.`` as its root."""
    env = RecordingEnvironment("/work/space")
    ops = ShellFileOperations(env)
    monkeypatch.setattr(file_operations, "_HOME", "/Users/alice")

    def execute(command, cwd=None, **kwargs):
        env.commands.append(command)
        env.cwds.append(cwd)
        if command.startswith("test -e"):
            return {"output": "exists\n", "returncode": 0}
        if command.startswith("command -v"):
            return {"output": "/usr/bin/rg\n", "returncode": 0}
        return {"output": "", "returncode": 1}

    env.execute = execute
    ops.search("*.txt", path="/Users/alice", target="files")
    ops.search("needle", path="/Users/alice", target="content")

    rg_commands = [(c, cwd) for c, cwd in zip(env.commands, env.cwds) if "'!Library/**'" in c]
    assert rg_commands, env.commands
    for command, cwd in rg_commands:
        assert cwd == "/Users/alice", (cwd, command)
        assert " cd " not in command, command
        assert "-- '.' " in command, command


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("native", ["0", "1"])
def test_pruned_search_does_not_move_the_session_cwd(tmp_path, monkeypatch, native):
    """Running rg from the root must not leave the agent's session cwd there:
    the next terminal call would run in $HOME."""
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", native)
    home, elsewhere = _home_with_protected_needle(tmp_path)
    monkeypatch.setattr(file_operations, "_HOME", str(home))
    env = LocalEnvironment(cwd=str(elsewhere))
    ops = ShellFileOperations(env)

    for kwargs in ({"target": "content"}, {"target": "content", "output_mode": "files_only"},
                   {"target": "files"}):
        ops.search("*.txt" if kwargs["target"] == "files" else "needle", path=str(home), **kwargs)
        assert Path(env.cwd).resolve() == elsewhere.resolve(), (kwargs, env.cwd)
    ops.search("NOPE", path=str(home), target="content")
    assert Path(env.cwd).resolve() == elsewhere.resolve(), env.cwd


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("native", ["0", "1"])
def test_real_ripgrep_prunes_protected_folder_under_a_symlinked_root(tmp_path, monkeypatch, native):
    """A root reached through a symlink (/var -> /private/var, a linked home)
    is not rg's canonical getcwd, so absolute-root globs would not bind. The
    pruning must hold anyway, and paths come back in the caller's form."""
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", native)
    real = tmp_path / "real"
    real.mkdir()
    _home_with_protected_needle(real)
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)
    home = linked / "Users" / "alice"
    monkeypatch.setattr(file_operations, "_HOME", str(home))
    ops = ShellFileOperations(LocalEnvironment(cwd=str(linked / "workspace")))
    visible = str(home / "safe" / "visible.txt")

    for output_mode in ("content", "files_only"):
        result = ops.search("needle", path=str(home), target="content", output_mode=output_mode)
        paths = [match.path for match in result.matches] or list(result.files)
        assert paths == [visible], (output_mode, paths)
    assert ops.search("*.txt", path=str(home), target="files").files == [visible]


@pytest.mark.platforms("macos")
def test_pruned_search_keeps_the_callers_relative_root_form(tmp_path, monkeypatch):
    """rg prints ``<root arg>/<rel>``; the ``.``-rooted run must give the same."""
    home, _elsewhere = _home_with_protected_needle(tmp_path)
    monkeypatch.setattr(file_operations, "_HOME", str(home))
    ops = ShellFileOperations(LocalEnvironment(cwd=str(home)))

    result = ops.search("needle", path=".", target="content", output_mode="files_only")

    assert result.files == ["./safe/visible.txt"]


@pytest.mark.platforms("macos")
def test_hidden_match_counts_does_not_descend_into_protected_folder(tmp_path, monkeypatch):
    """The completeness check walks hidden/ignored files with --no-ignore; it must
    keep the protected-folder pruning whatever the worker's cwd is."""
    home, elsewhere = _home_with_protected_needle(tmp_path)
    monkeypatch.setattr(file_operations, "_HOME", str(home))

    for cwd in (home, elsewhere):
        ops = ShellFileOperations(LocalEnvironment(cwd=str(cwd)))
        counts = ops.hidden_match_counts("needle", str(home), None)
        assert counts is not None
        assert list(counts) == [str(home / "safe" / "visible.txt")], (cwd, counts)
