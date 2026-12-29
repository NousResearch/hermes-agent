"""A write whose content stops halfway leaves the existing file alone, on every shell backend, and a
whole one keeps the file's mode."""

import stat

import pytest

from hermes_cli.ssh_workspace_fs import SshWorkspaceFs, SshWorkspaceFsError
from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations


class _RemoteShell:
    """A shell backend that is not the local one; while ``cut`` is set only half of stdin arrives, then
    EOF: what the remote end sees when the connection drops."""

    timeout = 30

    def __init__(self, cwd):
        self.cwd = self._remote_home = str(cwd)
        self.cut = False
        self._bash = LocalEnvironment(cwd=self.cwd)

    def execute(self, command, cwd="", *, stdin_data=None, **kwargs):
        if self.cut and stdin_data:
            stdin_data = stdin_data[:len(stdin_data) // 2]
        # A fixed umask: under the host's own 077 every new file is private anyway.
        return self._bash.execute(f"umask 022\n{command}", cwd or self.cwd, stdin_data=stdin_data, **kwargs)


def _agent_write(shell, path, content):
    return ShellFileOperations(shell, cwd=shell.cwd).write_file(path, content).error


def _editor_save(shell, path, content):
    try:
        SshWorkspaceFs(shell).write_text(path, content, max_bytes=10_000)  # windows-footgun: ok — not a Path
    except SshWorkspaceFsError as exc:
        return exc.code


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("write", [_agent_write, _editor_save])
def test_content_cut_off_halfway_leaves_the_file_alone(tmp_path, write):
    folder = tmp_path / "project"
    folder.mkdir()
    shell, target = _RemoteShell(folder), folder / "notes.txt"
    target.write_text("old\n", encoding="utf-8")
    new = "héllo wörld\n" * 50
    shell.cut = True
    assert write(shell, str(target), new)
    assert target.read_bytes() == b"old\n"
    assert [p.name for p in folder.iterdir()] == ["notes.txt"]
    shell.cut = False
    assert not write(shell, str(target), new)
    assert target.read_bytes() == new.encode()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("write", [_agent_write, _editor_save])
@pytest.mark.parametrize("mode", [0o600, 0o755, 0o640])
def test_a_write_keeps_the_mode_of_the_file_it_replaces(tmp_path, write, mode):
    """A private file must not come back readable by others, nor a script without its exec bit."""
    shell, target = _RemoteShell(tmp_path), tmp_path / "deploy.sh"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(mode)
    assert not write(shell, str(target), "new\n")
    assert target.read_text(encoding="utf-8") == "new\n"
    assert stat.S_IMODE(target.stat().st_mode) == mode


@pytest.mark.platforms("posix")
def test_an_editor_save_over_a_link_to_a_private_file_stays_private(tmp_path):
    """The save swaps the link for a file, which holds what the private file held."""
    shell, private, link = _RemoteShell(tmp_path), tmp_path / "private.txt", tmp_path / "link.txt"
    private.write_text("old\n", encoding="utf-8")
    private.chmod(0o600)
    link.symlink_to(private)
    assert not _editor_save(shell, str(link), "new\n")
    assert link.read_text(encoding="utf-8") == "new\n"
    assert stat.S_IMODE(link.stat().st_mode) == 0o600


def _spy(shell, folder, name, script):
    """Put a program *name* first on the shell's PATH: *script*, then the real one."""
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(f'#!/bin/sh\n{script}\nPATH="$REAL_PATH" exec {name} "$@"\n', encoding="utf-8")
    (folder / name).chmod(0o755)
    run = shell.execute
    shell.execute = lambda command, *args, **kwargs: run(
        f'export REAL_PATH="$PATH" PATH="{folder}:$PATH"\n{command}', *args, **kwargs)


@pytest.mark.platforms("posix")
def test_an_editor_save_stages_a_private_file_unreadable_to_others(tmp_path):
    """The staged copy already holds the new text, so it is private before the rename, not after."""
    shell, target, seen = _RemoteShell(tmp_path), tmp_path / "secret.txt", tmp_path / "seen"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o600)
    # wc checks the staged copy before anything else is done to it.
    _spy(shell, tmp_path / "bin", "wc", f'ls -l "{tmp_path}"/.secret.txt.hermes-tmp-* > "{seen}"')
    assert not _editor_save(shell, str(target), "new\n")
    assert seen.read_text(encoding="utf-8").startswith("-rw-------")


@pytest.mark.platforms("posix")
def test_an_editor_save_gives_the_file_back_to_its_owner(tmp_path):
    shell, target, seen = _RemoteShell(tmp_path), tmp_path / "notes.txt", tmp_path / "seen"
    target.write_text("old\n", encoding="utf-8")
    old = target.stat()
    _spy(shell, tmp_path / "bin", "chown", f'printf %s "$1" > "{seen}"')
    assert not _editor_save(shell, str(target), "new\n")
    assert seen.read_text(encoding="utf-8") == f"{old.st_uid}:{old.st_gid}"


@pytest.mark.platforms("posix")
def test_an_editor_save_of_a_new_file_gets_the_default_mode(tmp_path):
    shell, target = _RemoteShell(tmp_path), tmp_path / "new.txt"
    assert not _editor_save(shell, str(target), "new\n")
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
